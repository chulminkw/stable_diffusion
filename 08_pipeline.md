# 08. 완전한 Stable Diffusion 파이프라인 조립

## 학습 목표

- CLIP, U-Net, VAE, Sampler, CFG를 하나의 파이프라인으로 통합한다
- `.safetensors` 체크포인트를 로드하고 키를 매핑하는 방법을 익힌다
- txt2img와 img2img 파이프라인을 완성한다
- Inpainting의 기본 원리를 이해한다
- Diffusers 라이브러리와 출력을 비교해 구현을 검증한다
- 메모리 최적화 기법을 적용한다

---

## 1. 전체 파이프라인 조립

### 1.1 모듈 간 데이터 흐름

```
텍스트 프롬프트
      │
      ▼
┌─────────────┐
│ CLIP Encoder│  → 텍스트 임베딩 (1, 77, 768)
└─────────────┘
                            ┌──────────────────┐
초기 노이즈 z_T ──────────▶│                  │
      ↑                     │   Denoising Loop │
      │                     │   (T → 0 스텝)   │
  latent space               │                  │
      │              ┌──────▶│  U-Net + CFG     │──────┐
      │              │       └──────────────────┘      │
      │              │                                  │
      │          ε_θ(z_t, t, c)                        ▼
      │              │                        z_{t-1} (더 깨끗한 latent)
      │              │
      │         Sampler.step()
      │
      ▼
┌─────────────┐
│ VAE Decoder │  latent → 픽셀 이미지 (1, 3, 512, 512)
└─────────────┘
      │
      ▼
   PIL Image
```

### 1.2 각 모듈의 역할 요약

| 모듈 | 입력 | 출력 | 해상도 |
|------|------|------|--------|
| CLIP | 텍스트 토큰 (77) | 임베딩 (77, 768) | - |
| VAE Encoder | 픽셀 이미지 (3, 512, 512) | latent (4, 64, 64) | 8x 압축 |
| U-Net | latent + t + 텍스트 임베딩 | 노이즈 예측 (4, 64, 64) | latent space |
| VAE Decoder | latent (4, 64, 64) | 픽셀 이미지 (3, 512, 512) | - |
| Sampler | ε_θ + x_t + t | x_{t-1} | latent space |

---

## 2. 사전학습 가중치 로딩

### 2.1 safetensors 포맷

Stable Diffusion의 가중치는 `.safetensors` 포맷으로 배포된다. PyTorch의 `.pt`/`.bin`에 비해:
- 악성 코드 실행 없음 (pickle 미사용)
- 더 빠른 로딩
- 메모리 매핑 지원

```python
from safetensors.torch import load_file
import torch

# SD 1.5 체크포인트 로드
state_dict = load_file("v1-5-pruned-emaonly.safetensors")

# 키 구조 확인
keys = list(state_dict.keys())
print(f"총 키 수: {len(keys)}")
print("처음 10개 키:")
for k in keys[:10]:
    print(f"  {k}: {state_dict[k].shape}")
```

### 2.2 SD 체크포인트 키 구조

단일 `.safetensors` 파일에 모든 모듈이 포함된다:

```
# U-Net 관련 키 (접두사: model.diffusion_model.)
model.diffusion_model.input_blocks.0.0.weight
model.diffusion_model.middle_block.0.in_layers.0.weight
model.diffusion_model.output_blocks.11.0.out_layers.3.weight

# VAE 관련 키 (접두사: first_stage_model.)
first_stage_model.encoder.conv_in.weight
first_stage_model.decoder.conv_out.bias
first_stage_model.quant_conv.weight

# CLIP 관련 키 (접두사: cond_stage_model.)
cond_stage_model.transformer.text_model.embeddings.token_embedding.weight
cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight
```

### 2.3 키 매핑 유틸리티

우리 모델의 키 이름이 체크포인트와 다를 경우 매핑이 필요하다:

```python
import torch
import torch.nn as nn
from typing import Dict, Tuple, List


def load_checkpoint_to_model(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    prefix: str = "",
    strict: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    체크포인트에서 모델로 가중치를 로드한다.

    Args:
        model: 가중치를 받을 PyTorch 모델
        state_dict: 체크포인트에서 로드한 state_dict
        prefix: 체크포인트 키에서 제거할 접두사
                예: "model.diffusion_model." 를 제거해 U-Net에 로드
        strict: True면 키 불일치 시 에러, False면 경고만

    Returns:
        (missing_keys, unexpected_keys)
    """
    # 접두사 제거 및 해당 키만 필터링
    filtered = {}
    for k, v in state_dict.items():
        if prefix and k.startswith(prefix):
            new_key = k[len(prefix):]
            filtered[new_key] = v
        elif not prefix:
            filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=strict)

    if missing:
        print(f"[경고] 모델에 없는 키 ({len(missing)}개):")
        for k in missing[:5]:
            print(f"  - {k}")
        if len(missing) > 5:
            print(f"  ... 외 {len(missing) - 5}개")

    if unexpected:
        print(f"[경고] 체크포인트에는 있지만 모델에 없는 키 ({len(unexpected)}개):")
        for k in unexpected[:5]:
            print(f"  - {k}")
        if len(unexpected) > 5:
            print(f"  ... 외 {len(unexpected) - 5}개")

    n_loaded = len(filtered) - len(unexpected)
    print(f"[성공] {n_loaded}개 텐서 로드 완료")
    return missing, unexpected


def load_stable_diffusion_checkpoint(
    checkpoint_path: str,
    unet: nn.Module,
    vae: nn.Module,
    clip: nn.Module,
    device: str = "cpu",
):
    """
    단일 .safetensors 파일에서 모든 모듈에 가중치를 분배해 로드.
    """
    from safetensors.torch import load_file

    print(f"체크포인트 로딩: {checkpoint_path}")
    state_dict = load_file(checkpoint_path, device=device)

    print("\n--- U-Net 로드 ---")
    load_checkpoint_to_model(unet, state_dict, prefix="model.diffusion_model.", strict=False)

    print("\n--- VAE 로드 ---")
    load_checkpoint_to_model(vae, state_dict, prefix="first_stage_model.", strict=False)

    print("\n--- CLIP 로드 ---")
    load_checkpoint_to_model(clip, state_dict, prefix="cond_stage_model.", strict=False)

    print("\n체크포인트 로드 완료!")
    return unet, vae, clip


# ── 키 이름 변환이 필요한 경우 ───────────────────────────────────────

def rename_keys(state_dict: Dict, rename_map: Dict[str, str]) -> Dict:
    """
    특정 키 이름을 변환한다.
    예: diffusers 형식 ↔ CompVis 형식 변환
    """
    new_sd = {}
    for k, v in state_dict.items():
        new_key = rename_map.get(k, k)  # 매핑에 없으면 원래 키 유지
        new_sd[new_key] = v
    return new_sd


# CompVis → diffusers 키 변환 예시 (일부)
COMPVIS_TO_DIFFUSERS_UNET = {
    "model.diffusion_model.input_blocks.0.0.weight": "conv_in.weight",
    "model.diffusion_model.input_blocks.0.0.bias":   "conv_in.bias",
    "model.diffusion_model.out.0.weight":             "conv_norm_out.weight",
    "model.diffusion_model.out.0.bias":               "conv_norm_out.bias",
    "model.diffusion_model.out.2.weight":             "conv_out.weight",
    "model.diffusion_model.out.2.bias":               "conv_out.bias",
    # ... (실제로는 수백 개의 매핑 필요)
}
```

---

## 3. txt2img 파이프라인 완성

```python
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Optional, Union
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel


class StableDiffusionPipeline:
    """
    Stable Diffusion 1.x txt2img/img2img 파이프라인.
    
    사용 예시:
        pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
        image = pipe.generate("a cat on a moon")
    """

    # VAE scaling factor (SD에서 latent를 [-1, 1] 범위로 정규화)
    VAE_SCALE_FACTOR = 0.18215

    def __init__(
        self,
        vae: AutoencoderKL,
        unet: UNet2DConditionModel,
        clip: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        sampler,              # DDIMSampler 또는 DDPMSampler
        device: str = "cuda",
    ):
        self.vae       = vae.to(device)
        self.unet      = unet.to(device)
        self.clip      = clip.to(device)
        self.tokenizer = tokenizer
        self.sampler   = sampler
        self.device    = device

        # 추론 시 gradient 불필요
        self.vae.eval()
        self.unet.eval()
        self.clip.eval()

    @classmethod
    def from_pretrained(cls, model_id: str, device: str = "cuda", **kwargs):
        """Hugging Face Hub에서 모델을 로드한다."""
        from diffusers import DDIMScheduler

        tokenizer    = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        clip         = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
        vae          = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
        unet         = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")

        # DDIM 샘플러 사용 (기본)
        from tutorial_06_sampler import DDIMSampler  # 이전 튜토리얼 코드
        sampler = DDIMSampler()

        return cls(vae=vae, unet=unet, clip=clip, tokenizer=tokenizer,
                   sampler=sampler, device=device)

    # ── 텍스트 인코딩 ────────────────────────────────────────────────

    @torch.no_grad()
    def _encode_prompt(
        self,
        prompt: str,
        negative_prompt: str = "",
        batch_size: int = 1,
    ) -> torch.Tensor:
        """
        프롬프트와 negative 프롬프트를 함께 인코딩.
        
        Returns:
            context: (2*batch_size, 77, 768) [uncond, cond] 순서
        """
        # 토크나이징
        def tokenize(text):
            return self.tokenizer(
                text,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,  # 77
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(self.device)

        # Conditional 임베딩
        cond_tokens   = tokenize([prompt] * batch_size)
        cond_emb      = self.clip(cond_tokens).last_hidden_state        # (B, 77, 768)

        # Unconditional (negative) 임베딩
        uncond_tokens = tokenize([negative_prompt] * batch_size)
        uncond_emb    = self.clip(uncond_tokens).last_hidden_state       # (B, 77, 768)

        # [uncond, cond] 순으로 합치기 (CFG 배치 처리용)
        return torch.cat([uncond_emb, cond_emb], dim=0)                  # (2B, 77, 768)

    # ── Latent → 이미지 변환 ─────────────────────────────────────────

    @torch.no_grad()
    def _decode_latent(self, latent: torch.Tensor) -> Image.Image:
        """
        VAE로 latent를 디코딩해 PIL Image로 변환.
        
        Args:
            latent: (1, 4, H/8, W/8)
        Returns:
            PIL.Image
        """
        # VAE scaling factor 역적용
        latent = latent / self.VAE_SCALE_FACTOR

        # VAE 디코딩
        image = self.vae.decode(latent).sample      # (1, 3, H, W), range: [-1, 1]

        # [-1, 1] → [0, 1] → [0, 255]
        image = (image / 2 + 0.5).clamp(0, 1)
        image = (image.squeeze(0).permute(1, 2, 0) * 255).to(torch.uint8)
        image = image.cpu().numpy()

        return Image.fromarray(image)

    # ── 이미지 → Latent 변환 ─────────────────────────────────────────

    @torch.no_grad()
    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        PIL Image를 VAE latent로 인코딩.
        
        Args:
            image: PIL.Image, 크기는 8의 배수여야 함
        Returns:
            latent: (1, 4, H/8, W/8)
        """
        # PIL → tensor, [0, 255] → [-1, 1]
        img_array = np.array(image.convert("RGB")).astype(np.float32)
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        img_tensor = (img_tensor / 127.5 - 1.0).to(self.device)                 # [-1, 1]

        # VAE 인코딩 (분포의 평균값 사용)
        latent_dist = self.vae.encode(img_tensor).latent_dist
        latent      = latent_dist.mean * self.VAE_SCALE_FACTOR                   # (1, 4, H/8, W/8)

        return latent

    # ── txt2img ──────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        height: int = 512,
        width: int = 512,
        seed: int = None,
        eta: float = 0.0,       # DDIM eta (0=결정론적)
    ) -> Image.Image:
        """
        텍스트 프롬프트에서 이미지를 생성한다 (txt2img).

        Args:
            prompt: 생성할 이미지를 설명하는 텍스트
            negative_prompt: 원하지 않는 요소를 설명하는 텍스트
            num_inference_steps: Denoising 스텝 수 (DDIM 기본: 50)
            guidance_scale: CFG scale w (기본: 7.5)
            height: 출력 이미지 높이 (8의 배수)
            width: 출력 이미지 너비 (8의 배수)
            seed: 재현성을 위한 랜덤 시드 (None이면 랜덤)
            eta: DDIM eta (0.0=결정론적, 1.0=DDPM과 동치)

        Returns:
            PIL.Image
        """
        # ── 1. 텍스트 인코딩 ─────────────────────────────────────────
        context = self._encode_prompt(prompt, negative_prompt)  # (2, 77, 768)

        # ── 2. 초기 latent 노이즈 생성 ────────────────────────────────
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        latent_h = height // 8
        latent_w = width  // 8
        latent   = torch.randn(
            1, 4, latent_h, latent_w,
            generator=generator,
            device=self.device,
        )

        # ── 3. Sampler 설정 ───────────────────────────────────────────
        self.sampler.set_inference_timesteps(num_inference_steps, eta=eta)

        # ── 4. Denoising 루프 (CFG 포함) ──────────────────────────────
        for i, t in enumerate(self.sampler.timesteps):
            # CFG를 위해 latent를 두 배로 복제
            latent_input = torch.cat([latent, latent], dim=0)      # (2, 4, H, W)
            t_tensor     = torch.tensor([t], device=self.device)

            # U-Net으로 노이즈 예측 (배치 2: [uncond, cond])
            noise_pred_both = self.unet(
                latent_input,
                t_tensor,
                encoder_hidden_states=context,
            ).sample                                                # (2, 4, H, W)

            # CFG 적용
            noise_uncond, noise_cond = noise_pred_both.chunk(2, dim=0)
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

            # Reverse step
            latent = self.sampler.step(noise_pred, t.item(), latent, generator=generator)

            # 진행 상황 출력 (선택)
            if (i + 1) % 10 == 0:
                print(f"  Step {i+1}/{num_inference_steps}")

        # ── 5. Latent → 이미지 변환 ───────────────────────────────────
        return self._decode_latent(latent)
```

---

## 4. img2img 구현

### 4.1 원리

img2img는 기존 이미지를 변형하는 방식이다:

1. 입력 이미지를 VAE로 latent로 인코딩
2. 지정된 timestep $t_{start}$까지 노이즈 추가 (forward process)
3. $t_{start}$부터 0까지 denoising

`strength` 파라미터가 $t_{start}$를 결정한다:
- `strength=1.0`: 처음부터 완전히 재생성 (txt2img와 동일)
- `strength=0.5`: 절반만 denoising → 원본 이미지 구조 보존
- `strength=0.3`: 약한 변화 → 원본에 가까운 결과

```
strength=0.8 예시 (50 스텝 기준):
t_start = int(0.8 * 50) = 40번째 스텝부터 시작
즉, timestep[40] = T × 0.8 ≈ 800 에서 denoising 시작
```

### 4.2 PyTorch 구현

```python
    @torch.no_grad()
    def img2img(
        self,
        image: Image.Image,
        prompt: str,
        negative_prompt: str = "",
        strength: float = 0.8,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: int = None,
        eta: float = 0.0,
    ) -> Image.Image:
        """
        이미지를 입력으로 받아 프롬프트에 맞게 변형한다 (img2img).

        Args:
            image: 변형할 입력 PIL.Image
            prompt: 변형 방향을 설명하는 텍스트
            strength: 변형 강도 (0.0=변화없음, 1.0=완전재생성)
            ...

        Returns:
            변형된 PIL.Image
        """
        # 입력 이미지를 height/width에 맞게 리사이즈
        image = image.resize((512, 512), Image.LANCZOS)

        # ── 1. 입력 이미지 → latent ──────────────────────────────────
        init_latent = self._encode_image(image)                     # (1, 4, 64, 64)

        # ── 2. 텍스트 인코딩 ─────────────────────────────────────────
        context = self._encode_prompt(prompt, negative_prompt)      # (2, 77, 768)

        # ── 3. Sampler 설정 및 시작 timestep 계산 ────────────────────
        self.sampler.set_inference_timesteps(num_inference_steps, eta=eta)

        # strength에 따라 시작 timestep 인덱스 결정
        # strength=0.8, 50 스텝이면 t_start_idx=40 (50*0.8)
        t_start_idx = int(num_inference_steps * (1 - strength))
        timesteps   = self.sampler.timesteps[t_start_idx:]          # 해당 인덱스부터 역방향

        # 시작 timestep (가장 큰 t 값)
        t_start = timesteps[0].item()

        # ── 4. 초기 latent에 노이즈 추가 (forward process) ───────────
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        noise  = torch.randn(init_latent.shape, generator=generator, device=self.device)
        latent = self.sampler.add_noise(
            init_latent,
            noise,
            torch.tensor([t_start], device=self.device),
        )

        # ── 5. t_start에서 0까지 Denoising ───────────────────────────
        for i, t in enumerate(timesteps):
            latent_input = torch.cat([latent, latent], dim=0)
            t_tensor     = torch.tensor([t], device=self.device)

            noise_pred_both = self.unet(
                latent_input, t_tensor,
                encoder_hidden_states=context,
            ).sample

            noise_uncond, noise_cond = noise_pred_both.chunk(2, dim=0)
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

            latent = self.sampler.step(noise_pred, t.item(), latent, generator=generator)

        # ── 6. Latent → 이미지 변환 ───────────────────────────────────
        return self._decode_latent(latent)


# ── strength 값에 따른 동작 설명 ────────────────────────────────────

STRENGTH_GUIDE = """
strength 값 가이드:

0.0 ~ 0.2: 거의 변화 없음. 색조 보정, 미세 조정에 적합.
0.3 ~ 0.5: 스타일 변경. 원본 구조(레이아웃)는 유지.
0.6 ~ 0.8: 중간 변형. 원본과 다른 새로운 이미지.
0.9 ~ 1.0: 거의 txt2img. 원본은 색상/구도 힌트만 제공.

일반적 권장값: 0.7 ~ 0.8
"""
```

---

## 5. Inpainting 개념

### 5.1 기본 원리

Inpainting은 이미지의 특정 영역(마스크 영역)만 새로 생성하고, 나머지는 원본을 유지한다.

### 5.2 RePainting 기법 (단순 구현)

```python
    @torch.no_grad()
    def inpaint(
        self,
        image: Image.Image,
        mask: Image.Image,          # 흰색(255) = 수정할 영역, 검정(0) = 유지할 영역
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: int = None,
    ) -> Image.Image:
        """
        마스크 영역을 프롬프트에 맞게 재생성한다 (inpainting).
        
        SimplePainting 방식:
        - 각 denoising 스텝에서 마스크 외부 영역을 원본 latent로 교체
        - 마스크 내부만 실제로 denoising
        
        주의: 더 정확한 inpainting은 SD-Inpainting 모델 사용 권장
        """
        image = image.resize((512, 512), Image.LANCZOS)
        mask  = mask.resize((64, 64), Image.NEAREST)       # latent 해상도

        # 마스크를 latent 해상도 tensor로 변환
        # 마스크: 1=수정, 0=유지
        mask_array  = np.array(mask.convert("L")) / 255.0  # (64, 64)
        mask_tensor = torch.from_numpy(mask_array).float().to(self.device)
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 64, 64)
        mask_tensor = mask_tensor.expand(-1, 4, -1, -1)      # (1, 4, 64, 64)

        # 원본 이미지 latent
        original_latent = self._encode_image(image)          # (1, 4, 64, 64)

        # 텍스트 인코딩
        context = self._encode_prompt(prompt, negative_prompt)

        # 초기 노이즈 (마스크 영역에 적용)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        self.sampler.set_inference_timesteps(num_inference_steps)

        # x_T: 마스크 영역은 순수 노이즈, 비마스크 영역은 원본 noised
        noise  = torch.randn(original_latent.shape, generator=generator, device=self.device)
        latent = noise.clone()

        for i, t in enumerate(self.sampler.timesteps):
            # ── RePainting 핵심: 매 스텝마다 비마스크 영역을 원본으로 교체 ──
            # 비마스크 영역에 해당하는 노이즈 추가 수준의 원본 latent 계산
            noised_original = self.sampler.add_noise(
                original_latent,
                noise,
                torch.tensor([t], device=self.device),
            )
            # 마스크=1인 영역: denoising, 마스크=0인 영역: 원본 noised
            latent = mask_tensor * latent + (1 - mask_tensor) * noised_original

            # U-Net 추론 및 CFG
            latent_input    = torch.cat([latent, latent], dim=0)
            t_tensor        = torch.tensor([t], device=self.device)
            noise_pred_both = self.unet(latent_input, t_tensor, encoder_hidden_states=context).sample
            noise_uncond, noise_cond = noise_pred_both.chunk(2, dim=0)
            noise_pred      = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            latent          = self.sampler.step(noise_pred, t.item(), latent)

        # 마지막: 비마스크 영역을 원본으로 최종 교체
        latent = mask_tensor * latent + (1 - mask_tensor) * original_latent

        return self._decode_latent(latent)
```

---

## 6. 결과 검증

### 6.1 diffusers 라이브러리와 출력 비교

```python
import torch
import numpy as np
from PIL import Image
from diffusers import StableDiffusionPipeline as DiffusersPipeline


def compare_with_diffusers(
    our_pipeline: StableDiffusionPipeline,
    model_id: str = "runwayml/stable-diffusion-v1-5",
    prompt: str = "a photo of an astronaut riding a horse on mars",
    seed: int = 42,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
):
    """
    우리 구현과 diffusers 라이브러리의 출력을 비교한다.
    
    동일한 시드, 동일한 하이퍼파라미터를 사용하면 숫자적으로 거의 동일해야 함.
    """
    # ── 1. Diffusers 파이프라인으로 생성 ──────────────────────────────
    ref_pipe = DiffusersPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
    ).to("cuda")
    ref_pipe.set_progress_bar_config(disable=True)

    generator = torch.Generator("cuda").manual_seed(seed)
    ref_image = ref_pipe(
        prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    ).images[0]

    # ── 2. 우리 파이프라인으로 생성 ────────────────────────────────────
    our_image = our_pipeline.generate(
        prompt=prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        seed=seed,
    )

    # ── 3. 수치 비교 ────────────────────────────────────────────────────
    ref_arr = np.array(ref_image).astype(float)
    our_arr = np.array(our_image).astype(float)

    mae  = np.abs(ref_arr - our_arr).mean()
    psnr = 20 * np.log10(255.0 / (np.sqrt(np.mean((ref_arr - our_arr)**2)) + 1e-8))

    print("=" * 50)
    print(f"MAE  (낮을수록 좋음): {mae:.2f} (픽셀값 0~255 기준)")
    print(f"PSNR (높을수록 좋음): {psnr:.1f} dB")
    print(f"완벽한 일치: MAE=0, PSNR=∞")
    print(f"시각적으로 동일: MAE < 5, PSNR > 40 dB")
    print("=" * 50)

    # ── 4. 나란히 저장 ──────────────────────────────────────────────────
    comparison = Image.new("RGB", (1024, 512))
    comparison.paste(ref_image, (0, 0))
    comparison.paste(our_image, (512, 0))

    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(comparison)
    draw.text((10, 480), "Diffusers (Reference)", fill=(255, 255, 255))
    draw.text((522, 480), f"Our Implementation (MAE={mae:.1f})", fill=(255, 255, 255))
    comparison.save("comparison.png")
    print("비교 이미지 저장: comparison.png")

    return {"mae": mae, "psnr": psnr, "ref": ref_image, "ours": our_image}


# ── 레이어별 수치 검증 ────────────────────────────────────────────────

def verify_unet_output(our_unet, ref_unet, device="cuda"):
    """U-Net 출력이 일치하는지 레이어별로 검증."""
    test_input   = torch.randn(1, 4, 64, 64, device=device)
    test_t       = torch.tensor([500], device=device)
    test_context = torch.randn(1, 77, 768, device=device)

    with torch.no_grad():
        our_out = our_unet(test_input, test_t, encoder_hidden_states=test_context).sample
        ref_out = ref_unet(test_input, test_t, encoder_hidden_states=test_context).sample

    max_diff = (our_out - ref_out).abs().max().item()
    print(f"U-Net 최대 절대 오차: {max_diff:.6f}")
    print(f"수치적 동일 여부 (atol=1e-4): {max_diff < 1e-4}")
    return max_diff


def verify_vae_roundtrip(vae, device="cuda"):
    """VAE encode → decode 왕복 오차 확인."""
    test_img = torch.rand(1, 3, 512, 512, device=device) * 2 - 1  # [-1, 1]
    with torch.no_grad():
        latent   = vae.encode(test_img).latent_dist.mean
        decoded  = vae.decode(latent).sample
    mse = (test_img - decoded).pow(2).mean().item()
    print(f"VAE 왕복 MSE: {mse:.4f} (0에 가까울수록 완벽)")
    return mse
```

---

## 7. 메모리 최적화

### 7.1 FP16 추론

```python
def enable_fp16(pipeline: StableDiffusionPipeline):
    """
    모든 모델을 float16으로 변환.
    메모리 절반 사용, 속도 1.5~2배 향상.
    
    주의: VAE는 fp32로 유지하는 것이 권장됨 (디코딩 아티팩트 방지)
    """
    pipeline.unet = pipeline.unet.to(torch.float16)
    pipeline.clip = pipeline.clip.to(torch.float16)
    # VAE는 fp32 유지 또는 슬라이싱 사용
    print("U-Net, CLIP → float16 변환 완료")
    print(f"예상 VRAM: {estimate_vram_usage(pipeline):.1f} GB")


def estimate_vram_usage(pipeline) -> float:
    """대략적인 VRAM 사용량 추정 (GB)."""
    total_params = 0
    for model in [pipeline.unet, pipeline.vae, pipeline.clip]:
        for param in model.parameters():
            total_params += param.numel() * param.element_size()
    return total_params / (1024 ** 3)


# ── 사용 예시 ─────────────────────────────────────────────────────────

# fp16으로 파이프라인 구성
from diffusers import StableDiffusionPipeline as DiffusersPipeline
pipe = DiffusersPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,      # 처음부터 fp16으로 로드
    variant="fp16",                 # fp16 variant 직접 사용
).to("cuda")
```

### 7.2 Attention Slicing

```python
def enable_attention_slicing(pipeline: StableDiffusionPipeline, slice_size: int = 1):
    """
    Attention 계산을 여러 슬라이스로 나눠 VRAM 절약.
    
    원리:
    - 일반: Q(B,H,S,D) @ K(B,H,S,D) → Attention(B,H,S,S) — S×S 크기 행렬
    - 슬라이싱: Q를 slice_size개 청크로 나눠 순차 계산
    
    slice_size=1: 최대 메모리 절약 (속도 약 30% 감소)
    slice_size=4: 균형
    slice_size=None: 비활성화
    """
    def _attention_sliced_forward(self_attn, slice_size):
        """Attention 모듈의 forward를 sliced 버전으로 교체."""
        original_forward = self_attn.forward

        def sliced_forward(query, key, value, **kwargs):
            batch_size, seq_len, _ = query.shape
            head_dim = self_attn.head_dim

            # Query를 slice_size개 청크로 분할
            query_slices = query.split(slice_size * self_attn.heads, dim=1)
            hidden_slices = []

            for q_slice in query_slices:
                attn_weights = torch.baddbmm(
                    torch.empty(q_slice.shape[0], q_slice.shape[1], key.shape[1],
                                device=query.device, dtype=query.dtype),
                    q_slice, key.transpose(-1, -2),
                    beta=0, alpha=self_attn.scale
                )
                attn_weights = attn_weights.softmax(dim=-1)
                hidden_slices.append(attn_weights @ value)

            return torch.cat(hidden_slices, dim=1)

        self_attn.forward = sliced_forward

    # U-Net의 모든 Attention 모듈에 적용
    for module in pipeline.unet.modules():
        if hasattr(module, 'heads'):  # Multi-head attention 모듈
            _attention_sliced_forward(module, slice_size)

    print(f"Attention Slicing 활성화 (slice_size={slice_size})")
    print("VRAM 절약: ~30%, 속도 감소: ~20%")


# Diffusers에서는 간단하게:
# pipe.enable_attention_slicing()
```

### 7.3 Sequential CPU Offloading

```python
def enable_cpu_offload_concept():
    """
    Sequential CPU Offloading 개념 설명.
    
    원리:
    - 모든 모델을 CPU에 보관
    - 각 모듈이 필요할 때만 GPU로 이동 (forward 직전)
    - forward 완료 후 즉시 CPU로 반환
    
    실행 순서:
    1. CLIP: CPU → GPU (텍스트 인코딩) → CPU
    2. U-Net: CPU → GPU (매 denoising 스텝) → CPU
    3. VAE: CPU → GPU (디코딩) → CPU
    
    VRAM 필요량: 가장 큰 단일 모듈 크기만큼 (보통 U-Net: ~3.5GB)
    대신 속도가 매우 느려짐 (CPU-GPU 전송 오버헤드)
    """

    class CPUOffloadContext:
        def __init__(self, model: nn.Module, device: str = "cuda"):
            self.model  = model
            self.device = device

        def __enter__(self):
            self.model.to(self.device)
            return self.model

        def __exit__(self, *args):
            self.model.to("cpu")
            torch.cuda.empty_cache()

    # 사용 예시
    # with CPUOffloadContext(unet, "cuda") as m:
    #     output = m(latent, t, context)
    # (unet은 자동으로 CPU로 돌아감)

    # Diffusers에서는:
    # pipe.enable_sequential_cpu_offload()  # 자동 처리
    print("Sequential CPU Offloading: 각 모듈을 사용할 때만 GPU로 이동")
    print("VRAM: ~3.5GB (기본 ~6GB에서 절약), 속도: 느려짐")


# ── 최적화 옵션 비교표 ────────────────────────────────────────────────

print("""
메모리 최적화 옵션 비교 (SD 1.5, 512×512 기준):

옵션                      | VRAM    | 속도        | 품질
─────────────────────────────────────────────────────
기본 (fp32)               | ~10 GB  | 1x          | 최고
fp16                      | ~5 GB   | 1.5-2x      | 동일
fp16 + Attention Slicing  | ~3.5 GB | 1.2x        | 동일
Sequential CPU Offload    | ~3.5 GB | 0.5x (느림) | 동일
xFormers Attention        | ~4 GB   | 1.8x        | 동일
VAE Tiling (큰 이미지용) | 추가없음 | 약간느림    | 동일

권장: fp16 + (VRAM 부족 시) Attention Slicing
""")
```

### 7.4 xFormers 메모리 효율적 Attention

```python
def enable_xformers(pipeline: StableDiffusionPipeline):
    """
    xFormers를 사용해 메모리 효율적인 Attention 연산.
    
    설치: pip install xformers
    
    장점: Flash Attention 기반, 메모리 O(n) (기본 O(n^2)), 속도도 빠름
    조건: CUDA GPU + xformers 설치 필요
    """
    try:
        import xformers
        pipeline.unet.enable_xformers_memory_efficient_attention()
        print("xFormers 메모리 효율적 Attention 활성화")
    except ImportError:
        print("xFormers 미설치. pip install xformers 실행 후 재시도")
    except Exception as e:
        print(f"xFormers 활성화 실패: {e}")
```

---

## 8. 완전한 파이프라인 실행 예시

```python
import torch
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDIMScheduler,
)
from transformers import CLIPTextModel, CLIPTokenizer


def run_full_pipeline():
    """
    완전한 파이프라인 실행 예시.
    """
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "runwayml/stable-diffusion-v1-5"

    print("모델 로딩 중...")
    tokenizer    = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
    unet         = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
    vae          = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
    scheduler    = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")

    # fp16 최적화 (GPU 메모리 절약)
    text_encoder = text_encoder.to(device, dtype=torch.float16)
    unet         = unet.to(device, dtype=torch.float16)
    vae          = vae.to(device, dtype=torch.float32)  # VAE는 fp32

    print("생성 시작...")
    generator = torch.Generator(device=device).manual_seed(42)

    # ── txt2img ──────────────────────────────────────────────────────
    prompt          = "a majestic dragon flying over a castle, fantasy art, detailed"
    negative_prompt = "blurry, low quality, deformed, ugly, watermark"

    # 텍스트 인코딩
    def encode(text, batch=1):
        tokens = tokenizer(
            [text] * batch, padding="max_length",
            max_length=77, truncation=True, return_tensors="pt"
        ).input_ids.to(device)
        with torch.no_grad():
            return text_encoder(tokens).last_hidden_state.to(dtype=torch.float16)

    cond_emb   = encode(prompt)
    uncond_emb = encode(negative_prompt)
    context    = torch.cat([uncond_emb, cond_emb])

    # 초기 노이즈
    latent = torch.randn(1, 4, 64, 64, generator=generator, device=device, dtype=torch.float16)

    # DDIM 추론
    scheduler.set_timesteps(50)
    for i, t in enumerate(scheduler.timesteps):
        lat_in         = torch.cat([latent, latent])
        with torch.no_grad():
            noise_both = unet(lat_in, t, encoder_hidden_states=context).sample
        n_u, n_c   = noise_both.chunk(2)
        noise_pred = n_u + 7.5 * (n_c - n_u)
        latent     = scheduler.step(noise_pred, t, latent, generator=generator).prev_sample

    # VAE 디코딩
    latent = latent.to(torch.float32)
    with torch.no_grad():
        image = vae.decode(latent / 0.18215).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = (image.squeeze(0).permute(1, 2, 0) * 255).byte().cpu().numpy()

    from PIL import Image
    pil_image = Image.fromarray(image)
    pil_image.save("output_txt2img.png")
    print("txt2img 완료: output_txt2img.png")

    return pil_image


if __name__ == "__main__":
    output = run_full_pipeline()
```

---

## 요약

| 파이프라인 단계 | 코드 위치 | 핵심 포인트 |
|----------------|-----------|------------|
| 체크포인트 로드 | `load_stable_diffusion_checkpoint()` | 접두사 기반 키 분리 |
| 텍스트 인코딩 | `_encode_prompt()` | uncond + cond 배치 처리 |
| 초기 노이즈 | `torch.randn(1, 4, 64, 64)` | latent space = 64×64 |
| CFG 추론 | `noise_uncond + w*(cond-uncond)` | 배치 2배로 효율화 |
| VAE 디코딩 | `vae.decode(latent / 0.18215)` | scaling factor 필수 |
| img2img | `_encode_image + add_noise` | strength로 변형 강도 조절 |
| 메모리 최적화 | fp16 + attention_slicing | VRAM 50% 절약 |

이로써 "Stable Diffusion From Scratch" 시리즈의 핵심 구현이 완성되었다. VAE, CLIP, U-Net, Sampler, CFG, 그리고 전체 파이프라인까지 모든 구성요소를 직접 구현했다.
