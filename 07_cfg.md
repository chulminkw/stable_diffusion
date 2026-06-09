# 07. Classifier-Free Guidance (CFG)

## 학습 목표

- 조건부 생성($p(x|c)$)이 왜 어려운지 이해한다
- Classifier Guidance의 원리와 단점을 파악한다
- CFG를 수학적으로 유도하고 구현한다
- Negative Prompt의 수학적 의미를 이해한다
- CFG Scale에 따른 품질/다양성 트레이드오프를 실험한다

---

## 1. 조건부 생성의 문제

### 1.1 우리가 원하는 것

텍스트 프롬프트 $c$에 맞는 이미지를 생성하려면 다음 분포에서 샘플링해야 한다:

$$p(x | c) \propto p(x) \cdot p(c | x)$$

이를 score function(로그 기울기)으로 표현하면:

$$\nabla_x \log p(x | c) = \underbrace{\nabla_x \log p(x)}_{\text{unconditional score}} + \underbrace{\nabla_x \log p(c | x)}_{\text{likelihood gradient}}$$

문제는 $p(c | x)$, 즉 **이미지 $x$가 주어졌을 때 텍스트 $c$의 likelihood**를 어떻게 계산하느냐이다.

### 1.2 Diffusion 모델에서의 표현

Diffusion 모델은 score function을 $\epsilon_\theta$로 근사한다:

$$\epsilon_\theta(x_t, t) \approx -\sqrt{1 - \bar\alpha_t} \nabla_{x_t} \log p(x_t)$$

따라서 조건부 score는:

$$-\sqrt{1 - \bar\alpha_t} \nabla_{x_t} \log p(x_t | c)
= \underbrace{\epsilon_\theta(x_t, t)}_{\text{unconditional }\epsilon}
- \sqrt{1 - \bar\alpha_t} \underbrace{\nabla_{x_t} \log p(c | x_t)}_{\text{classifier gradient}}$$

---

## 2. Classifier Guidance (원래 방법)

Dhariwal & Nichol (2021)이 제안한 방법이다.

### 2.1 방법

1. **노이즈 이미지에 대해 학습된 분류기** $p_\phi(c | x_t)$를 별도로 학습한다
2. 샘플링 중 분류기의 gradient를 diffusion score에 더한다:

$$\hat\epsilon_\theta(x_t, c) = \epsilon_\theta(x_t, t) - w \sqrt{1 - \bar\alpha_t} \nabla_{x_t} \log p_\phi(c | x_t)$$

여기서 $w$는 guidance scale이다.

```python
# Classifier Guidance 개념 코드 (실제로는 별도 분류기 필요)
def classifier_guidance_step(unet, classifier, latent, t, class_label, guidance_scale=5.0):
    # U-Net으로 노이즈 예측
    with torch.no_grad():
        noise_pred = unet(latent, t)

    # 분류기 gradient 계산
    latent_grad = latent.detach().requires_grad_(True)
    log_probs   = classifier(latent_grad, t)
    log_prob_c  = log_probs[:, class_label].sum()
    grad        = torch.autograd.grad(log_prob_c, latent_grad)[0]

    # Score 보정
    noise_pred = noise_pred - guidance_scale * grad * (1 - scheduler.alphas_cumprod[t]).sqrt()
    return noise_pred
```

### 2.2 단점

- **별도의 분류기 학습 필요**: 노이즈가 있는 이미지에 대한 분류기를 따로 학습해야 한다
- **텍스트 조건에 적용 어려움**: 클래스 레이블은 쉽지만, 임의 텍스트에 대한 분류기는 불가능에 가깝다
- **추론 시 gradient 계산 필요**: 메모리와 시간 비용이 크다

---

## 3. Classifier-Free Guidance 유도

Ho & Salimans (2021)이 분류기 없이도 동일한 효과를 얻는 방법을 제안했다.

### 3.1 학습 방법

하나의 모델로 **conditional**과 **unconditional** 분포를 동시에 학습한다:

```
각 학습 배치에서:
  - 확률 p (예: 0.9): 텍스트 조건 c와 함께 학습  → ε_θ(x_t, c)
  - 확률 1-p (예: 0.1): 빈 텍스트 ∅로 학습       → ε_θ(x_t, ∅)
```

PyTorch 구현:

```python
def training_step(model, x_0, text_embedding, null_embedding, p_uncond=0.1):
    """
    CFG를 위한 학습 스텝.
    p_uncond 확률로 텍스트 조건을 null로 교체.
    """
    batch_size = x_0.shape[0]
    t          = torch.randint(0, 1000, (batch_size,))

    # Forward process: 노이즈 추가
    noise = torch.randn_like(x_0)
    x_t   = scheduler.add_noise(x_0, noise, t)

    # 랜덤하게 null 조건으로 교체
    mask            = torch.rand(batch_size) < p_uncond
    condition       = text_embedding.clone()
    condition[mask] = null_embedding  # null (empty text) embedding으로 교체

    # 노이즈 예측
    noise_pred = model(x_t, t, condition)
    loss       = F.mse_loss(noise_pred, noise)
    return loss
```

### 3.2 수학적 유도

Bayes' rule에서:

$$\log p(c | x) = \log p(x | c) - \log p(x) + \text{const}$$

따라서:

$$\nabla_x \log p(c | x) = \nabla_x \log p(x | c) - \nabla_x \log p(x)$$

Score function으로 변환하면:

$$\sqrt{1 - \bar\alpha_t} \nabla_{x_t} \log p(c | x_t)
\approx \underbrace{\epsilon_\theta(x_t, \emptyset)}_{\text{unconditional}}
- \underbrace{\epsilon_\theta(x_t, c)}_{\text{conditional}}$$

(부호에 주의: score = $-\epsilon_\theta / \sqrt{1-\bar\alpha_t}$)

Guided score:

$$\hat\epsilon_\theta(x_t, c)
= \underbrace{\epsilon_\theta(x_t, \emptyset)}_{\text{unconditional}}
+ w \cdot \underbrace{\left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \emptyset)\right)}_{\text{guidance direction}}$$

### 3.3 CFG 공식 (최종)

$$\boxed{
\hat\epsilon_\theta(x_t, c)
= \epsilon_\theta(x_t, \emptyset) + w \cdot \left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \emptyset)\right)
}$$

**직관적 해석**:
- $\epsilon_\theta(x_t, \emptyset)$: "일반적인 이미지" 방향
- $\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \emptyset)$: "프롬프트 c 방향으로의 이동 벡터"
- $w$: 그 방향으로 얼마나 강하게 밀지

### 3.4 $w$ 값에 따른 효과

| $w$ 값 | 효과 |
|--------|------|
| $w = 0$ | Unconditional 생성 (텍스트 무시) |
| $w = 1$ | 순수 conditional (guidance 없음, $\hat\epsilon = \epsilon_\theta(x_t, c)$) |
| $w = 7.5$ | 일반적 사용, 품질과 다양성 균형 |
| $w > 15$ | 과포화(over-saturation), 색상이 너무 강렬해짐 |

---

## 4. CFG 구현

### 4.1 기본 CFG Step

```python
import torch
import torch.nn as nn


def cfg_step(
    unet: nn.Module,
    latent: torch.Tensor,       # x_t, shape: (B, C, H, W)
    t: torch.Tensor,            # timestep
    cond_emb: torch.Tensor,     # 텍스트 임베딩, shape: (B, 77, 768)
    uncond_emb: torch.Tensor,   # null 임베딩, shape: (B, 77, 768)
    guidance_scale: float = 7.5,
) -> torch.Tensor:
    """
    CFG를 적용한 노이즈 예측.
    
    핵심 최적화: unconditional + conditional을 한 번의 forward pass로 처리.
    배치를 두 배로 만들어 U-Net을 한 번만 호출 → 속도 2배 향상.
    """
    # latent를 두 배로 복제 (unconditional + conditional)
    latent_input = torch.cat([latent, latent], dim=0)          # (2B, C, H, W)
    context      = torch.cat([uncond_emb, cond_emb], dim=0)    # (2B, 77, 768)

    # U-Net 한 번 호출로 두 예측 동시 계산
    noise_pred_both = unet(latent_input, t, context)            # (2B, C, H, W)

    # 분리
    noise_pred_uncond, noise_pred_cond = noise_pred_both.chunk(2, dim=0)

    # CFG 공식 적용
    guided = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

    return guided


# ── 완전한 추론 루프 ─────────────────────────────────────────────────

class CFGInference:
    """CFG를 포함한 완전한 추론 파이프라인."""

    def __init__(self, unet, sampler, text_encoder, tokenizer):
        self.unet         = unet
        self.sampler      = sampler
        self.text_encoder = text_encoder
        self.tokenizer    = tokenizer

    @torch.no_grad()
    def encode_text(self, prompt: str, device: str = "cuda") -> torch.Tensor:
        """텍스트를 CLIP 임베딩으로 변환."""
        tokens = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        return self.text_encoder(tokens).last_hidden_state  # (1, 77, 768)

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: int = 42,
        device: str = "cuda",
    ) -> torch.Tensor:
        """
        텍스트 프롬프트로부터 latent 생성.
        """
        generator = torch.Generator(device=device).manual_seed(seed)

        # 텍스트 인코딩
        cond_emb   = self.encode_text(prompt, device)           # (1, 77, 768)
        uncond_emb = self.encode_text("", device)               # (1, 77, 768)

        # 초기 노이즈
        latent = torch.randn(1, 4, 64, 64, generator=generator, device=device)

        # 샘플러 설정
        self.sampler.set_inference_timesteps(num_inference_steps)

        # Denoising 루프
        for t in self.sampler.timesteps:
            # CFG 적용 노이즈 예측
            noise_pred = cfg_step(
                self.unet, latent, t,
                cond_emb, uncond_emb, guidance_scale,
            )
            # Sampler로 x_{t-1} 계산
            latent = self.sampler.step(noise_pred, t.item(), latent)

        return latent  # VAE decode는 파이프라인에서 처리
```

### 4.2 메모리 효율적 구현 (배치 분리 버전)

GPU 메모리가 부족할 때 배치를 두 번에 나눠 처리:

```python
def cfg_step_memory_efficient(
    unet: nn.Module,
    latent: torch.Tensor,
    t: torch.Tensor,
    cond_emb: torch.Tensor,
    uncond_emb: torch.Tensor,
    guidance_scale: float = 7.5,
) -> torch.Tensor:
    """
    메모리 효율적 CFG: U-Net을 두 번 호출.
    배치 크기가 크거나 메모리가 부족할 때 사용.
    """
    with torch.no_grad():
        noise_pred_uncond = unet(latent, t, uncond_emb)
        noise_pred_cond   = unet(latent, t, cond_emb)

    return noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
```

---

## 5. Negative Prompt의 수학적 의미

### 5.1 유도

기본 CFG에서 $\emptyset$ (null embedding)을 **negative prompt 임베딩** $c_{neg}$로 교체한다:

$$\hat\epsilon_\theta(x_t, c, c_{neg})
= \epsilon_\theta(x_t, c_{neg}) + w \cdot \left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, c_{neg})\right)$$

**수학적 의미**:

일반 CFG는:
$$\hat\epsilon = \epsilon_\theta(x_t, \emptyset) + w(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \emptyset))$$

$\emptyset$을 $c_{neg}$로 바꾸면, guidance direction이 "$c$에서 $c_{neg}$를 뺀 방향"이 된다:

$$\hat\epsilon = \epsilon_\theta(x_t, c_{neg}) + w \cdot \underbrace{(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, c_{neg}))}_{"c \text{이지만 }c_{neg}\text{는 아닌}" \text{ 방향}}$$

즉, **$c_{neg}$로부터 멀어지면서 $c$에 가까워지는** 방향으로 이미지를 유도한다.

### 5.2 구현

```python
def cfg_step_with_negative_prompt(
    unet: nn.Module,
    latent: torch.Tensor,
    t: torch.Tensor,
    cond_emb: torch.Tensor,         # 원하는 텍스트 임베딩
    neg_cond_emb: torch.Tensor,     # 원하지 않는 텍스트 임베딩
    guidance_scale: float = 7.5,
) -> torch.Tensor:
    """
    Negative prompt를 사용한 CFG.
    
    Args:
        neg_cond_emb: negative prompt 임베딩.
                      예: "blurry, low quality, deformed, ugly, bad anatomy"
    """
    latent_input = torch.cat([latent, latent], dim=0)
    # neg_cond 먼저, cond 나중 순서로 배치
    context      = torch.cat([neg_cond_emb, cond_emb], dim=0)

    noise_pred_both = unet(latent_input, t, context)
    noise_pred_neg, noise_pred_cond = noise_pred_both.chunk(2, dim=0)

    # ε̂ = ε(x_t, c_neg) + w * (ε(x_t, c) - ε(x_t, c_neg))
    guided = noise_pred_neg + guidance_scale * (noise_pred_cond - noise_pred_neg)
    return guided


# ── 자주 쓰이는 negative prompt 예시 ──────────────────────────────

COMMON_NEGATIVE_PROMPTS = {
    "general":  "blurry, low quality, deformed, ugly, bad anatomy, watermark, signature",
    "portrait": "blurry, low quality, deformed face, extra limbs, bad proportions, watermark",
    "landscape":"blurry, low quality, oversaturated, watermark, text",
    "art":      "low quality, jpeg artifacts, watermark, signature, text",
}

# 사용 예시
neg_prompt = COMMON_NEGATIVE_PROMPTS["portrait"]
```

### 5.3 Multi-vector Negative Prompt

여러 negative prompt를 평균 내어 사용:

```python
def encode_multiple_negatives(text_encoder, tokenizer, negatives: list, device: str) -> torch.Tensor:
    """
    여러 negative prompt를 인코딩해 평균 취함.
    더 강력하고 세밀한 제어 가능.
    """
    embeddings = []
    for neg in negatives:
        tokens = tokenizer(
            neg, padding="max_length", max_length=77,
            truncation=True, return_tensors="pt"
        ).input_ids.to(device)
        emb = text_encoder(tokens).last_hidden_state
        embeddings.append(emb)

    # 평균 임베딩
    return torch.stack(embeddings, dim=0).mean(dim=0)
```

---

## 6. CFG Scale 효과 시각화

### 6.1 다양한 guidance_scale에서 실험

```python
import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Callable


def visualize_cfg_scale_effect(
    pipeline_generate: Callable,
    prompt: str = "a photo of a cat sitting on a chair",
    cfg_scales: list = [1.0, 3.0, 7.5, 10.0, 15.0, 20.0],
    seed: int = 42,
    num_steps: int = 50,
    save_path: str = "cfg_comparison.png",
):
    """
    다양한 CFG scale에서 생성된 이미지를 비교한다.
    
    Args:
        pipeline_generate: (prompt, cfg_scale, seed) → PIL.Image
        prompt: 생성에 사용할 텍스트 프롬프트
        cfg_scales: 비교할 guidance scale 목록
        seed: 재현성을 위한 랜덤 시드
    """
    n_cols  = len(cfg_scales)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))

    for i, w in enumerate(cfg_scales):
        img = pipeline_generate(prompt=prompt, guidance_scale=w, seed=seed, num_inference_steps=num_steps)
        axes[i].imshow(np.array(img))
        axes[i].set_title(f"w={w}", fontsize=12, fontweight="bold" if w == 7.5 else "normal")
        axes[i].axis("off")

    plt.suptitle(f'"{prompt}"\nCFG Scale 비교 (같은 시드: {seed})', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"비교 이미지 저장: {save_path}")


# ── CFG Scale 효과 해설 ──────────────────────────────────────────────

CFG_SCALE_GUIDE = """
CFG Scale (w) 효과 요약:

w = 1.0  → Guidance 없음. 프롬프트를 거의 무시.
           다양성 최고, 프롬프트 충실도 최저.

w = 3.0  → 약한 guidance. 프롬프트를 부분적으로 반영.
           부드럽고 자연스러운 이미지.

w = 7.5  → [권장] 일반적 사용. 품질과 다양성 균형.
           대부분의 프롬프트에 적합.

w = 10.0 → 강한 guidance. 프롬프트에 매우 충실.
           세부 묘사가 강조되나 약간 과포화 시작.

w = 15.0 → 매우 강한 guidance. 색상 과포화, 아티팩트 가능.
           특정 스타일 강조에 사용.

w = 20.0 → 과도한 guidance. 이미지가 부자연스러워짐.
           실험적 사용에만 적합.

트레이드오프:
  guidance scale ↑  →  프롬프트 충실도 ↑, 이미지 다양성 ↓, FID 악화
  guidance scale ↓  →  프롬프트 충실도 ↓, 이미지 다양성 ↑, FID 개선
"""

print(CFG_SCALE_GUIDE)
```

### 6.2 FID-CLIP 트레이드오프 측정

```python
def measure_cfg_tradeoff(
    pipeline,
    prompts: list,
    cfg_scales: list = [1, 3, 5, 7.5, 10, 15],
    n_samples: int = 100,
):
    """
    CFG scale에 따른 FID(다양성)와 CLIP score(프롬프트 충실도) 측정.
    
    실제 측정을 위해서는 torchmetrics의 FID, CLIPScore 사용:
        pip install torchmetrics[image]
    """
    import torchmetrics

    clip_scorer = torchmetrics.functional.multimodal.clip_score
    results = {}

    for w in cfg_scales:
        images = []
        for prompt in prompts[:n_samples]:
            img = pipeline(prompt=prompt, guidance_scale=w, seed=42)
            images.append(img)

        clip_s = clip_scorer(images, prompts[:n_samples], model_name_or_path="openai/clip-vit-base-patch16")
        results[w] = {"clip_score": clip_s.item()}
        print(f"w={w:5.1f} | CLIP Score: {clip_s:.3f}")

    return results
```

### 6.3 Prompt Adherence vs Quality 실험

```python
# 간단한 정성 평가 실험
def qualitative_cfg_test():
    """
    프롬프트 구성 요소별로 CFG scale에 따른 포함 여부 테스트.
    """
    prompts_with_details = [
        "a red apple on a wooden table with sunlight",  # 색상 + 물체 + 배경 + 조명
        "a tiny cat wearing a blue hat in a garden",     # 크기 + 물체 + 색상 + 장소
    ]

    # 각 프롬프트에 대해 w=3, 7.5, 15로 생성하고 프롬프트 요소 포함 여부 체크
    # (실제 측정은 CLIP 또는 사람 평가로 진행)
    print("실험 설계:")
    print("프롬프트의 세부 요소가 낮은 w에서 누락될 수 있음")
    print("w=7.5이 대부분의 요소를 포함하는 최적점")
```

---

## 7. CFG 구현 완성본 (학습 + 추론)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CFGTrainer:
    """
    CFG를 위한 학습 유틸리티.
    기존 diffusion 학습 코드에 최소한의 수정으로 CFG 추가.
    """

    def __init__(self, p_uncond: float = 0.1):
        """
        Args:
            p_uncond: null 조건으로 교체할 확률 (논문 권장: 0.1)
        """
        self.p_uncond = p_uncond

    def apply_cfg_conditioning(
        self,
        condition: torch.Tensor,    # 텍스트 임베딩, (B, 77, 768)
        null_embedding: torch.Tensor,  # null 임베딩, (1, 77, 768) 또는 (B, 77, 768)
    ) -> torch.Tensor:
        """
        학습 시 p_uncond 확률로 조건을 null로 교체.
        """
        batch_size = condition.shape[0]
        mask       = torch.rand(batch_size, device=condition.device) < self.p_uncond

        # null_embedding을 배치 크기에 맞게 확장
        if null_embedding.shape[0] == 1:
            null_emb_expanded = null_embedding.expand(batch_size, -1, -1)
        else:
            null_emb_expanded = null_embedding

        # mask가 True인 위치의 condition을 null로 교체
        mask_expanded = mask.view(batch_size, 1, 1).expand_as(condition)
        return torch.where(mask_expanded, null_emb_expanded, condition)


class CFGSampler:
    """
    추론 시 CFG를 적용하는 완성된 샘플러 래퍼.
    """

    def __init__(self, base_sampler, guidance_scale: float = 7.5):
        """
        Args:
            base_sampler: DDIMSampler 또는 DDPMSampler 인스턴스
            guidance_scale: CFG scale w
        """
        self.sampler        = base_sampler
        self.guidance_scale = guidance_scale

    @torch.no_grad()
    def sample(
        self,
        unet: nn.Module,
        latent_shape: tuple,
        cond_emb: torch.Tensor,
        uncond_emb: torch.Tensor,
        num_inference_steps: int = 50,
        generator: Optional[torch.Generator] = None,
        device: str = "cuda",
    ) -> torch.Tensor:
        """
        CFG를 적용한 완전한 denoising 루프.

        Args:
            unet: 노이즈 예측 네트워크
            latent_shape: 생성할 latent shape, 예: (1, 4, 64, 64)
            cond_emb: 조건 임베딩
            uncond_emb: 무조건 임베딩 (또는 negative prompt 임베딩)
            num_inference_steps: 추론 스텝 수
            generator: 재현성을 위한 random generator

        Returns:
            최종 latent x_0
        """
        self.sampler.set_inference_timesteps(num_inference_steps)

        # 초기 노이즈 x_T
        x = torch.randn(latent_shape, generator=generator, device=device)

        for t in self.sampler.timesteps:
            # Batched CFG: unconditional + conditional을 한 번에
            x_input  = torch.cat([x, x], dim=0)
            context  = torch.cat([uncond_emb, cond_emb], dim=0)
            t_tensor = torch.tensor([t], device=device).expand(x_input.shape[0])

            noise_pred_both   = unet(x_input, t_tensor, context)
            noise_uncond, noise_cond = noise_pred_both.chunk(2, dim=0)

            # CFG 공식
            noise_pred = noise_uncond + self.guidance_scale * (noise_cond - noise_uncond)

            # Reverse step
            x = self.sampler.step(noise_pred, t.item(), x, generator=generator)

        return x


# ── 전체 흐름 시연 ────────────────────────────────────────────────────

def demo_cfg():
    """
    CFG 전체 흐름 데모.
    실제 실행을 위해서는 unet, text_encoder, vae가 필요.
    """
    from diffusers import DDIMScheduler, AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "runwayml/stable-diffusion-v1-5"

    # 모델 로드
    tokenizer    = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)
    unet         = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").to(device)
    vae          = AutoencoderKL.from_pretrained(model_id, subfolder="vae").to(device)
    scheduler    = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")

    prompt  = "a beautiful landscape with mountains, photorealistic"
    neg     = "blurry, low quality, deformed"

    # 텍스트 인코딩
    def encode(text):
        tokens = tokenizer(text, padding="max_length", max_length=77,
                           truncation=True, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            return text_encoder(tokens).last_hidden_state

    cond_emb   = encode(prompt)
    uncond_emb = encode(neg)

    # CFG 샘플링
    generator = torch.Generator(device=device).manual_seed(42)
    scheduler.set_timesteps(50)

    latent = torch.randn(1, 4, 64, 64, generator=generator, device=device)

    for t in scheduler.timesteps:
        x_in    = torch.cat([latent, latent])
        ctx     = torch.cat([uncond_emb, cond_emb])
        with torch.no_grad():
            noise_both = unet(x_in, t, encoder_hidden_states=ctx).sample
        n_uncond, n_cond = noise_both.chunk(2)
        noise_pred       = n_uncond + 7.5 * (n_cond - n_uncond)
        latent           = scheduler.step(noise_pred, t, latent).prev_sample

    # VAE decode
    with torch.no_grad():
        image = vae.decode(latent / 0.18215).sample

    # 픽셀 범위 [0, 1]로 정규화
    image = (image / 2 + 0.5).clamp(0, 1)
    print(f"생성된 이미지 shape: {image.shape}")
    return image


if __name__ == "__main__":
    # CFG 학습 활성화 테스트
    trainer    = CFGTrainer(p_uncond=0.1)
    batch_cond = torch.randn(8, 77, 768)  # 8개 샘플의 텍스트 임베딩
    null_emb   = torch.zeros(1, 77, 768)  # null 임베딩

    applied = trainer.apply_cfg_conditioning(batch_cond, null_emb)
    n_null  = (applied == 0).all(dim=-1).all(dim=-1).sum().item()
    print(f"배치 8개 중 null로 교체된 수: {n_null} (기대값 ≈ 0.8)")
```

---

## 요약

| 개념 | 핵심 내용 |
|------|----------|
| 조건부 score | $\nabla \log p(x|c) = \nabla \log p(x) + \nabla \log p(c|x)$ |
| Classifier Guidance | 별도 분류기 필요, 텍스트에 부적합 |
| CFG 학습 | $p_{uncond}$로 null 조건 드롭아웃 |
| CFG 추론 | $\hat\epsilon = \epsilon_{uncond} + w(\epsilon_{cond} - \epsilon_{uncond})$ |
| Negative Prompt | null 대신 $c_{neg}$ 사용 → $c_{neg}$에서 멀어짐 |
| $w=7.5$ | 일반적 최적값, 품질/다양성 균형 |

다음 튜토리얼에서는 모든 모듈을 결합한 **완전한 Stable Diffusion 파이프라인**을 구현한다.
