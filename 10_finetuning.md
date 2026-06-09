# 10. Fine-tuning: LoRA, DreamBooth, ControlNet

이 튜토리얼에서는 이미 학습된 Stable Diffusion 모델에 새로운 개념이나 스타일을 효율적으로 주입하는 세 가지 주요 파인튜닝 기법을 다룹니다.

---

## 1. 왜 파인튜닝인가?

### Full Training vs Fine-tuning 비용 비교

| 항목 | Full Training | Fine-tuning (LoRA) |
|------|--------------|-------------------|
| 데이터 | 수억 쌍 | 수십 ~ 수천 쌍 |
| GPU 시간 | 수만 GPU-hours | 1~10 GPU-hours |
| 비용 | $10,000 ~ $1,000,000 | $1 ~ $10 |
| 저장 공간 | ~4GB (전체 가중치) | ~4MB (LoRA 가중치만) |
| 목표 | 범용 이미지 생성 | 특정 개념/스타일 주입 |

기본 아이디어: **사전학습 모델이 이미 세상의 시각적 지식을 갖추고 있다.** 우리는 특정 개념(나의 반려동물, 특정 화풍, 제품 사진 등)만 빠르게 학습시키면 된다.

---

## 2. LoRA (Low-Rank Adaptation)

### 이론적 배경

사전학습 모델의 가중치 행렬 $W \in \mathbb{R}^{d \times k}$는 고랭크(high-rank)입니다. 그러나 **파인튜닝 시 필요한 변화량** $\Delta W$는 낮은 랭크(low-rank)를 가진다는 가설에 기반합니다.

$$W' = W + \Delta W = W + BA$$

여기서:
- $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$
- $r \ll \min(d, k)$ (예: $r = 4$ 또는 $r = 8$)
- $W$는 **frozen**, $A$와 $B$만 **학습**

수정된 순전파:
$$h = Wx + \frac{\alpha}{r} BAx$$

- $\alpha$: scaling 하이퍼파라미터 (보통 $r$과 같게 설정하거나 1로 고정)
- $\frac{\alpha}{r}$: rank가 달라져도 learning rate를 재조정하지 않아도 되도록 하는 스케일링

### 파라미터 수 비교

예: Attention의 Q projection, $d = k = 768$, $r = 4$

| 방식 | 파라미터 수 |
|-----|-----------|
| Full weight $W$ | $768 \times 768 = 589,824$ |
| LoRA ($A + B$) | $768 \times 4 + 4 \times 768 = 6,144$ |
| 절감율 | **~99%** |

### LoRA 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LoRALinear(nn.Module):
    """
    기존 Linear 레이어를 LoRA로 감싸는 래퍼 모듈.
    
    forward: h = W*x + (alpha/rank) * B*(A*x)
    """
    def __init__(self, original_linear: nn.Linear, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.original_linear = original_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        # A: (rank, in_features) — Kaiming uniform 초기화
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        # B: (out_features, rank) — 0으로 초기화
        # B=0이면 학습 초기에 LoRA 기여 = 0 → 원래 모델과 동일하게 시작
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # 원본 가중치는 학습하지 않음
        self.original_linear.weight.requires_grad_(False)
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 원본 선형 변환
        original_out = self.original_linear(x)

        # LoRA 경로: x → A → B → scale
        # x: (..., in_features)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)  # (..., out_features)
        lora_out = lora_out * self.scaling

        return original_out + lora_out

    def merge_weights(self):
        """
        LoRA 가중치를 원본 가중치에 병합 (배포 시 사용).
        병합 후에는 추가 연산 없이 원본 Linear처럼 동작.
        """
        merged_weight = self.original_linear.weight + self.scaling * (self.lora_B @ self.lora_A)
        merged_linear = nn.Linear(
            self.original_linear.in_features,
            self.original_linear.out_features,
            bias=self.original_linear.bias is not None
        )
        merged_linear.weight.data = merged_weight
        if self.original_linear.bias is not None:
            merged_linear.bias.data = self.original_linear.bias.data.clone()
        return merged_linear


def inject_lora(unet: nn.Module, rank: int = 4, alpha: float = 1.0,
                target_modules: list = None) -> nn.Module:
    """
    U-Net의 Attention 레이어에 LoRA를 주입.
    
    Args:
        unet: 대상 U-Net 모델
        rank: LoRA rank
        alpha: LoRA scaling
        target_modules: LoRA를 적용할 모듈 이름 패턴 (None이면 기본값 사용)
    
    Returns:
        LoRA가 주입된 U-Net (in-place 수정)
    """
    if target_modules is None:
        # Attention의 Q, K, V, output projection에만 LoRA 적용
        target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    lora_layers = {}  # 추적용

    for name, module in unet.named_modules():
        # 모듈 이름이 target_modules 중 하나로 끝나는 경우
        if any(name.endswith(target) for target in target_modules):
            if isinstance(module, nn.Linear):
                # 부모 모듈과 자식 이름 분리
                parent_name, child_name = name.rsplit(".", 1)
                parent = unet.get_submodule(parent_name)

                # LoRALinear로 교체
                lora_layer = LoRALinear(module, rank=rank, alpha=alpha)
                setattr(parent, child_name, lora_layer)
                lora_layers[name] = lora_layer

    print(f"LoRA injected into {len(lora_layers)} layers")
    return unet


def get_lora_parameters(unet: nn.Module) -> list:
    """U-Net에서 LoRA 파라미터만 추출"""
    lora_params = []
    for module in unet.modules():
        if isinstance(module, LoRALinear):
            lora_params.extend([module.lora_A, module.lora_B])
    return lora_params


def save_lora_weights(unet: nn.Module, path: str):
    """LoRA 가중치만 저장 (~MB 수준)"""
    lora_state = {}
    for name, module in unet.named_modules():
        if isinstance(module, LoRALinear):
            lora_state[f"{name}.lora_A"] = module.lora_A.data
            lora_state[f"{name}.lora_B"] = module.lora_B.data
    torch.save(lora_state, path)
    print(f"LoRA weights saved to {path} "
          f"({sum(v.numel() for v in lora_state.values()) * 4 / 1024 / 1024:.2f} MB)")


def load_lora_weights(unet: nn.Module, path: str):
    """저장된 LoRA 가중치 로드"""
    lora_state = torch.load(path, map_location="cpu")
    for name, module in unet.named_modules():
        if isinstance(module, LoRALinear):
            if f"{name}.lora_A" in lora_state:
                module.lora_A.data = lora_state[f"{name}.lora_A"]
                module.lora_B.data = lora_state[f"{name}.lora_B"]
    print(f"LoRA weights loaded from {path}")
```

### LoRA 학습

```python
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler

def train_lora(unet, vae, clip, dataloader, scheduler,
               num_steps=5000, rank=4, alpha=1.0, lr=1e-4):
    """
    LoRA 파인튜닝 메인 함수.
    """
    device = next(unet.parameters()).device

    # 1. LoRA 주입
    unet = inject_lora(unet, rank=rank, alpha=alpha)

    # 2. 모든 파라미터 동결 후 LoRA만 학습 가능하게 설정
    unet.requires_grad_(False)
    lora_params = get_lora_parameters(unet)
    for p in lora_params:
        p.requires_grad_(True)

    total_params = sum(p.numel() for p in lora_params)
    print(f"Trainable parameters: {total_params:,} "
          f"({total_params * 4 / 1024 / 1024:.2f} MB)")

    # 3. Optimizer는 LoRA 파라미터만
    optimizer = AdamW(lora_params, lr=lr, weight_decay=0.0)
    scaler = GradScaler()

    vae.eval().requires_grad_(False).to(device)
    clip.eval().requires_grad_(False).to(device)
    unet.train()

    step = 0
    for batch in dataloader:
        if step >= num_steps:
            break

        images, token_ids = [x.to(device) for x in batch]
        batch_size = images.shape[0]

        with torch.no_grad():
            with autocast():
                latents = vae.encode(images).latent_dist.sample() * 0.18215
                text_emb = clip(token_ids).last_hidden_state

        t = torch.randint(0, 1000, (batch_size,), device=device)
        noise = torch.randn_like(latents)
        noisy_latents = scheduler.add_noise(latents, noise, t)

        optimizer.zero_grad()
        with autocast():
            noise_pred = unet(noisy_latents, t, text_emb)
            loss = F.mse_loss(noise_pred, noise)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        step += 1
        if step % 100 == 0:
            print(f"Step {step}/{num_steps} | Loss: {loss.item():.4f}")

    # LoRA 가중치 저장
    save_lora_weights(unet, "lora_weights.pt")
    return unet
```

---

## 3. DreamBooth

### 이론

DreamBooth는 **특정 피사체(사람, 반려동물, 스타일)** 를 모델이 기억하도록 하는 파인튜닝 기법입니다.

**핵심 아이디어:**
1. 희귀한 토큰 identifier를 피사체에 연결 (예: `"a [V] dog"`)
   - `[V]`는 실제로 잘 쓰이지 않는 토큰 (예: `"sks"`)
   - 모델이 `sks`를 특정 강아지와 연결하도록 학습
2. **Prior Preservation Loss**: 기존 개념("dog")을 잊지 않도록 방지
   - 클래스 이미지를 함께 사용해 언어 드리프트(language drift) 방지

### Loss 함수

$$\mathcal{L} = \underbrace{\mathbb{E}\left[\|\epsilon - \epsilon_\theta(x_t^{sub}, t, c_{sub})\|^2\right]}_{\text{Subject Loss}} + \lambda \underbrace{\mathbb{E}\left[\|\epsilon - \epsilon_\theta(x_t^{prior}, t, c_{prior})\|^2\right]}_{\text{Prior Preservation Loss}}$$

- $c_{sub}$: 피사체 캡션, 예: `"a photo of sks dog"`
- $c_{prior}$: 클래스 캡션, 예: `"a photo of a dog"`
- $\lambda$: 보통 0.5 ~ 1.0

**Prior Preservation Loss가 필요한 이유:**
- DreamBooth 없이 학습하면 모델이 `"dog"`라는 단어를 `sks dog`의 모습으로 덮어씌워 버림
- 클래스 이미지를 함께 학습함으로써 `"dog"` 개념을 유지

### DreamBooth 구현

```python
class DreamBoothTrainer:
    """
    DreamBooth 파인튜닝.
    
    - subject_images: 학습할 피사체 이미지 (보통 3~30장)
    - class_images: Prior 보존을 위한 클래스 이미지
                    (SD 자체로 생성하거나 인터넷에서 수집)
    """
    def __init__(
        self,
        unet: nn.Module,
        vae,
        clip,
        tokenizer,
        subject_images: list,    # 피사체 이미지 경로 리스트
        subject_prompt: str,     # "a photo of sks dog"
        class_prompt: str,       # "a photo of a dog"
        class_images: list,      # 클래스 이미지 경로 리스트
        prior_loss_weight: float = 1.0,
        learning_rate: float = 5e-6,
        image_size: int = 512,
    ):
        self.unet = unet
        self.vae = vae
        self.clip = clip
        self.prior_loss_weight = prior_loss_weight

        device = next(unet.parameters()).device
        self.device = device
        self.scheduler = DDPMScheduler()

        # 데이터셋 생성
        transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

        # 피사체 이미지 (적은 수, 예: 5~20장)
        self.subject_images = self._load_images(subject_images, transform)
        self.subject_prompt_ids = self._encode_prompt(tokenizer, subject_prompt)

        # 클래스 이미지 (피사체 이미지의 ~2배 수 권장)
        self.class_images = self._load_images(class_images, transform)
        self.class_prompt_ids = self._encode_prompt(tokenizer, class_prompt)

        # Optimizer (전체 U-Net 파인튜닝, 낮은 lr 사용)
        self.optimizer = AdamW(unet.parameters(), lr=learning_rate, weight_decay=1e-2)

    def _load_images(self, paths, transform):
        images = []
        for path in paths:
            img = Image.open(path).convert("RGB")
            images.append(transform(img))
        return torch.stack(images).to(self.device)  # (N, 3, H, W)

    def _encode_prompt(self, tokenizer, prompt):
        tokens = tokenizer(
            prompt, padding="max_length", max_length=77,
            truncation=True, return_tensors="pt"
        )
        return tokens.input_ids.to(self.device)  # (1, 77)

    def train_step(self) -> dict:
        """
        한 스텝 학습.
        반환: {"loss": total, "subject_loss": ..., "prior_loss": ...}
        """
        vae = self.vae
        clip = self.clip
        device = self.device

        # ── 피사체 이미지 배치 (랜덤 샘플링) ─────────────────────────
        idx = torch.randint(0, len(self.subject_images), (1,))
        subject_img = self.subject_images[idx]   # (1, 3, H, W)

        with torch.no_grad():
            sub_latents = vae.encode(subject_img).latent_dist.sample() * 0.18215
            sub_text_emb = clip(self.subject_prompt_ids).last_hidden_state

        t = torch.randint(0, 1000, (1,), device=device)
        sub_noise = torch.randn_like(sub_latents)
        sub_noisy = self.scheduler.add_noise(sub_latents, sub_noise, t)

        sub_pred = self.unet(sub_noisy, t, sub_text_emb)
        subject_loss = F.mse_loss(sub_pred, sub_noise)

        # ── 클래스 이미지 배치 (Prior Preservation) ───────────────────
        idx = torch.randint(0, len(self.class_images), (1,))
        class_img = self.class_images[idx]       # (1, 3, H, W)

        with torch.no_grad():
            cls_latents = vae.encode(class_img).latent_dist.sample() * 0.18215
            cls_text_emb = clip(self.class_prompt_ids).last_hidden_state

        t_cls = torch.randint(0, 1000, (1,), device=device)
        cls_noise = torch.randn_like(cls_latents)
        cls_noisy = self.scheduler.add_noise(cls_latents, cls_noise, t_cls)

        cls_pred = self.unet(cls_noisy, t_cls, cls_text_emb)
        prior_loss = F.mse_loss(cls_pred, cls_noise)

        # ── 총 Loss ───────────────────────────────────────────────────
        total_loss = subject_loss + self.prior_loss_weight * prior_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.unet.parameters(), 1.0)
        self.optimizer.step()

        return {
            "loss": total_loss.item(),
            "subject_loss": subject_loss.item(),
            "prior_loss": prior_loss.item(),
        }

    def train(self, num_steps: int = 800, log_interval: int = 50):
        """
        DreamBooth 학습 메인 루프.
        
        보통 500~1000 스텝으로 수렴.
        너무 많이 학습하면 overfitting → 텍스트 편집 능력 상실.
        """
        self.unet.train()
        self.vae.eval()
        self.clip.eval()

        print(f"DreamBooth training for {num_steps} steps...")
        print(f"Subject images: {len(self.subject_images)}")
        print(f"Class images: {len(self.class_images)}")

        for step in range(1, num_steps + 1):
            metrics = self.train_step()

            if step % log_interval == 0:
                print(
                    f"Step {step}/{num_steps} | "
                    f"Total: {metrics['loss']:.4f} | "
                    f"Subject: {metrics['subject_loss']:.4f} | "
                    f"Prior: {metrics['prior_loss']:.4f}"
                )

        print("DreamBooth training complete!")


def generate_class_images_with_sd(pipeline, class_prompt: str,
                                   num_images: int = 200,
                                   save_dir: str = "class_images"):
    """
    Prior Preservation을 위한 클래스 이미지를 SD 자체로 생성.
    (인터넷 이미지 대신 사용 가능)
    """
    import os
    os.makedirs(save_dir, exist_ok=True)

    print(f"Generating {num_images} class images for: '{class_prompt}'")
    for i in range(num_images):
        image = pipeline(class_prompt, num_inference_steps=50).images[0]
        image.save(os.path.join(save_dir, f"{i:05d}.jpg"))

    print(f"Class images saved to {save_dir}/")
```

### DreamBooth 사용 예시

```python
# 학습 예시:
# subject_prompt = "a photo of sks dog"  (sks = 희귀 토큰 identifier)
# class_prompt   = "a photo of a dog"

# 학습 후 추론:
# "a sks dog wearing a red hat"
# "a sks dog on the beach"
# → 내 강아지가 모자를 쓰거나 해변에 있는 이미지 생성
```

---

## 4. ControlNet

### 이론

ControlNet은 **공간적 조건(edge map, depth map, pose, scribble 등)** 을 SD에 추가하는 기법입니다. 기존 SD의 텍스트 조건만으로는 이미지의 구조(레이아웃, 포즈)를 정밀하게 제어하기 어렵습니다.

**핵심 아이디어:**
1. U-Net의 인코더를 복사하여 **ControlNet 브랜치** 생성
2. 조건 이미지(edge map 등)를 ControlNet에 입력
3. ControlNet의 출력을 **zero convolution**을 통해 원본 U-Net에 더함

**Zero Convolution:**
- 초기화 시 가중치와 bias가 모두 0인 1×1 컨볼루션
- 학습 초기: ControlNet 기여 = 0 → 원본 SD 동작 보존
- 학습 진행: 점차 ControlNet 기여가 활성화

### ControlNet 아키텍처

```
입력 이미지 (noisy latent)
        │
   ┌────┴────────────────────────────┐
   │         U-Net                    │
   │  Encoder ──→ Bottleneck ──→ Decoder
   │    │                        ↑   │
   └────┼────────────────────────┼───┘
        │                    zero_conv 출력들 (+)
        │
   ┌────┴────────────────────────────┐
   │       ControlNet                 │
   │  Condition Encoder (CNN)         │
   │        ↓                         │
   │  Copy of U-Net Encoder           │
   │   (학습 가능)                     │
   │    L1 → zero_conv → ──────────→ +decoder_skip_1
   │    L2 → zero_conv → ──────────→ +decoder_skip_2
   │    L3 → zero_conv → ──────────→ +decoder_skip_3
   │  Bottleneck → zero_conv → ──→ +bottleneck
   └─────────────────────────────────┘
```

### ControlNet 구현

```python
import copy


class ZeroConv2d(nn.Module):
    """
    Zero-initialized 1x1 컨볼루션.
    학습 초기에 ControlNet의 영향이 0이 되도록 보장.
    """
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        # 가중치와 bias를 0으로 초기화
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConditionEncoder(nn.Module):
    """
    조건 이미지 (edge map, depth map 등)를 latent 공간으로 변환하는 작은 CNN.
    (B, 3, H, W) → (B, latent_channels, H/8, W/8)
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 320):
        super().__init__()
        # Progressively downsample by 8x
        self.encoder = nn.Sequential(
            # (B, 3,   H,   W)
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),    # /2
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 96, 3, stride=2, padding=1),    # /4
            nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(96, out_channels, 3, stride=2, padding=1),  # /8
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        return self.encoder(condition)


class ControlNet(nn.Module):
    """
    U-Net 인코더의 복사본 + zero convolutions.
    조건 이미지(edge map, depth, pose 등)를 받아
    각 인코더 레벨에서 제어 신호를 생성.
    """
    def __init__(self, unet: nn.Module):
        super().__init__()

        # 1. U-Net 인코더 블록들을 깊은 복사
        #    (실제 구현은 U-Net 구조에 따라 다름)
        self.input_conv = copy.deepcopy(unet.conv_in)

        self.encoder_blocks = nn.ModuleList([
            copy.deepcopy(block) for block in unet.down_blocks
        ])
        self.bottleneck = copy.deepcopy(unet.mid_block)

        # 2. 조건 이미지 인코더
        self.condition_encoder = ConditionEncoder(
            in_channels=3,
            out_channels=unet.conv_in.out_channels
        )

        # 3. 각 인코더 레벨 + bottleneck에 zero convolution 추가
        encoder_channels = self._get_encoder_channels(unet)
        self.zero_convs = nn.ModuleList([
            ZeroConv2d(ch) for ch in encoder_channels
        ])
        self.bottleneck_zero_conv = ZeroConv2d(encoder_channels[-1])

    def _get_encoder_channels(self, unet) -> list:
        """U-Net 각 다운 블록의 출력 채널 수 반환"""
        # 실제 값: SD 1.5 기준 [320, 320, 640, 640, 1280, 1280, 1280]
        # 아래는 예시
        channels = []
        for block in unet.down_blocks:
            if hasattr(block, 'resnets'):
                for resnet in block.resnets:
                    channels.append(resnet.out_channels)
        return channels

    def forward(
        self,
        x: torch.Tensor,          # (B, 4, 64, 64) noisy latent
        t: torch.Tensor,           # (B,) timestep
        context: torch.Tensor,     # (B, 77, 768) text embedding
        condition: torch.Tensor,   # (B, 3, 512, 512) control image
    ) -> list:
        """
        반환: list of control tensors, 각 인코더 레벨에 더해질 값들
        """
        # 조건 이미지를 latent 해상도로 변환
        cond_features = self.condition_encoder(condition)  # (B, C, 64, 64)

        # U-Net 인코더 순전파 (조건 특징 추가)
        h = self.input_conv(x) + cond_features

        control_outputs = []
        for block, zero_conv in zip(self.encoder_blocks, self.zero_convs):
            h = block(h, t, context)
            control_outputs.append(zero_conv(h))  # zero conv 통해 출력

        # Bottleneck
        h = self.bottleneck(h, t, context)
        control_outputs.append(self.bottleneck_zero_conv(h))

        return control_outputs  # 각 skip connection에 더해질 값들


class ControlledUNet(nn.Module):
    """
    ControlNet의 출력을 받아서 처리하는 U-Net 래퍼.
    ControlNet 출력을 skip connection에 더함.
    """
    def __init__(self, unet: nn.Module, controlnet: ControlNet):
        super().__init__()
        self.unet = unet
        self.controlnet = controlnet

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor,
        condition: torch.Tensor,
        controlnet_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Args:
            condition: edge map / depth map (B, 3, H, W)
            controlnet_scale: ControlNet 강도 (0~1, 런타임에 조절 가능)
        """
        # ControlNet 순전파 → skip connection들
        control_outputs = self.controlnet(x, t, context, condition)

        # U-Net 순전파 with control outputs
        # (실제로는 U-Net 내부의 skip connection 추가 로직)
        # Diffusers 라이브러리 스타일:
        output = self.unet(
            x, t, context,
            down_block_additional_residuals=[c * controlnet_scale
                                              for c in control_outputs[:-1]],
            mid_block_additional_residual=control_outputs[-1] * controlnet_scale,
        ).sample

        return output


def train_controlnet(controlnet, unet, vae, clip, dataloader,
                     condition_type="edge", num_steps=50000, lr=1e-5):
    """
    ControlNet 학습.
    
    원본 U-Net은 frozen, ControlNet만 학습.
    
    Args:
        condition_type: "edge", "depth", "pose" 등
        dataloader: (image, condition_image, caption) 트리플 반환
    """
    device = next(unet.parameters()).device

    # 원본 U-Net frozen
    unet.eval().requires_grad_(False)
    vae.eval().requires_grad_(False)
    clip.eval().requires_grad_(False)

    # ControlNet만 학습
    controlnet.train().requires_grad_(True)

    optimizer = AdamW(controlnet.parameters(), lr=lr)
    scheduler_noise = DDPMScheduler()
    scaler = GradScaler()

    step = 0
    for batch in dataloader:
        if step >= num_steps:
            break

        images, conditions, token_ids = [x.to(device) for x in batch]
        # images: (B, 3, 512, 512) 원본 이미지
        # conditions: (B, 3, 512, 512) edge/depth map 등
        # token_ids: (B, 77)

        with torch.no_grad():
            with autocast():
                latents = vae.encode(images).latent_dist.sample() * 0.18215
                text_emb = clip(token_ids).last_hidden_state

        t = torch.randint(0, 1000, (images.shape[0],), device=device)
        noise = torch.randn_like(latents)
        noisy_latents = scheduler_noise.add_noise(latents, noise, t)

        optimizer.zero_grad()
        with autocast():
            # ControlNet + U-Net 순전파
            control_outputs = controlnet(noisy_latents, t, text_emb, conditions)
            noise_pred = unet(
                noisy_latents, t, text_emb,
                down_block_additional_residuals=control_outputs[:-1],
                mid_block_additional_residual=control_outputs[-1],
            ).sample
            loss = F.mse_loss(noise_pred, noise)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(controlnet.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        if step % 500 == 0:
            print(f"Step {step}/{num_steps} | Loss: {loss.item():.4f}")

    torch.save(controlnet.state_dict(), f"controlnet_{condition_type}.pt")
    print(f"ControlNet ({condition_type}) saved!")
```

### 엣지 맵 추출 예시 (Canny)

```python
import cv2
import numpy as np
from PIL import Image

def extract_canny_edge(image: Image.Image,
                        low_threshold: int = 100,
                        high_threshold: int = 200) -> Image.Image:
    """
    PIL Image → Canny edge map (PIL Image).
    ControlNet의 edge 조건으로 사용.
    """
    img_np = np.array(image.convert("L"))  # grayscale
    edges = cv2.Canny(img_np, low_threshold, high_threshold)
    # 3채널로 변환 (ControlNet 입력 형식)
    edges_rgb = np.stack([edges] * 3, axis=-1)
    return Image.fromarray(edges_rgb)
```

---

## 요약 및 기법 선택 가이드

| 기법 | 데이터 필요량 | 저장 크기 | 목적 | 학습 시간 |
|------|------------|---------|------|---------|
| **LoRA** | 수백~수천 장 | ~4MB | 스타일/도메인 적응 | 수십 분 |
| **DreamBooth** | 3~30장 | 전체 U-Net (~4GB) | 특정 피사체 학습 | 10~30분 |
| **DreamBooth + LoRA** | 3~30장 | ~4MB | 특정 피사체 (경량) | 10~30분 |
| **ControlNet** | 수만~수십만 쌍 | ~1.4GB | 공간적 제어 추가 | 수일 |

### 선택 기준

- **내 반려동물/인물**을 생성하고 싶다 → **DreamBooth** (또는 DreamBooth + LoRA)
- **특정 화풍/스타일**로 전환하고 싶다 → **LoRA**
- **엣지/포즈/뎁스**로 이미지 구조를 제어하고 싶다 → **ControlNet**
- 매우 **적은 VRAM**으로 학습해야 한다 → **LoRA** (rank=4~8)

이전 튜토리얼: [09. Training from Scratch](09_training.md) | 다음 튜토리얼: [11. Modern Architectures](11_modern_architectures.md)
