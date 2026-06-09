# 09. Stable Diffusion 학습 (Training from Scratch)

이 튜토리얼에서는 Stable Diffusion 모델을 처음부터 학습시키는 방법을 다룹니다. VAE와 CLIP은 사전학습된 가중치를 사용하고, **U-Net만 학습**합니다.

---

## 1. 학습 목표 정리

### 무엇을 학습하는가?

Stable Diffusion에서 학습하는 컴포넌트는 오직 **U-Net** 하나입니다.

| 컴포넌트 | 학습 여부 | 이유 |
|---------|----------|------|
| VAE (Encoder/Decoder) | **Frozen** | 이미 이미지-잠재공간 인코딩/디코딩 능숙 |
| CLIP Text Encoder | **Frozen** | 이미 텍스트-이미지 정렬 능숙 |
| U-Net | **Trainable** | 노이즈 제거 능력을 학습해야 함 |

### 학습 목표 함수 (Loss)

$$\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon,\ t,\ c)\|^2\right]$$

풀어서 설명하면:
- $x_0$: 원본 이미지의 잠재 벡터 (VAE로 인코딩)
- $\epsilon \sim \mathcal{N}(0, I)$: 랜덤 가우시안 노이즈
- $t \sim \text{Uniform}(1, T)$: 랜덤 타임스텝
- $\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon$: 타임스텝 $t$에서의 노이즈 이미지 (forward process)
- $c$: 텍스트 조건 (CLIP embedding)
- $\epsilon_\theta(\cdot)$: U-Net의 예측값

U-Net은 노이즈가 섞인 잠재 벡터를 보고, **어떤 노이즈가 섞였는지** 예측하도록 학습됩니다.

---

## 2. 데이터 준비

### 데이터셋 형식

LAION 스타일의 이미지-텍스트 쌍 데이터셋이 필요합니다:
```
dataset/
  images/
    00001.jpg
    00002.jpg
    ...
  captions/
    00001.txt  ("a photo of a cat sitting on a sofa")
    00002.txt  ("sunset over the mountains")
    ...
```

### Dataset 클래스 구현

```python
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from transformers import CLIPTokenizer

class TextImageDataset(Dataset):
    def __init__(self, image_paths, captions, image_size=512):
        """
        Args:
            image_paths: list of image file paths
            captions: list of caption strings (same length as image_paths)
            image_size: target image size (square)
        """
        assert len(image_paths) == len(captions)
        self.image_paths = image_paths
        self.captions = captions
        self.image_size = image_size

        # 이미지 전처리 파이프라인
        # [-1, 1] 범위로 정규화 (VAE 입력 형식)
        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),                         # [0, 1]
            transforms.Normalize([0.5, 0.5, 0.5],          # [-1, 1]
                                  [0.5, 0.5, 0.5]),
        ])

        # CLIP 토크나이저
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 1. 이미지 로드 및 전처리 → (3, 512, 512), 값 범위 [-1, 1]
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image_tensor = self.transform(image)

        # 2. 캡션 토크나이징 → (77,) token ids
        # max_length=77은 CLIP의 컨텍스트 길이
        tokens = self.tokenizer(
            self.captions[idx],
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        token_ids = tokens.input_ids.squeeze(0)  # (77,)

        return image_tensor, token_ids


def create_dataloader(image_dir, caption_dir, image_size=512, batch_size=4, num_workers=4):
    """데이터셋 디렉토리에서 DataLoader 생성"""
    image_paths = []
    captions = []

    for fname in sorted(os.listdir(image_dir)):
        if fname.endswith(('.jpg', '.jpeg', '.png', '.webp')):
            stem = os.path.splitext(fname)[0]
            cap_path = os.path.join(caption_dir, stem + '.txt')
            if os.path.exists(cap_path):
                image_paths.append(os.path.join(image_dir, fname))
                with open(cap_path, 'r', encoding='utf-8') as f:
                    captions.append(f.read().strip())

    dataset = TextImageDataset(image_paths, captions, image_size=image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    return loader
```

### 데이터 전처리 시각적 정리

```
원본 이미지 (arbitrary size)
        │
  Resize (shorter side = 512)
        │
  CenterCrop (512 × 512)
        │
  ToTensor → [0, 1]
        │
  Normalize(mean=0.5, std=0.5) → [-1, 1]
        │
  image_tensor: shape (3, 512, 512)
```

---

## 3. 학습 루프 구현

### Noise Scheduler 설정

```python
import torch
import torch.nn.functional as F
import numpy as np

class DDPMScheduler:
    """
    DDPM Forward Process:
      q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
    """
    def __init__(self, num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012):
        self.num_train_timesteps = num_train_timesteps

        # Linear beta schedule (DDPM 원본)
        # 실제 SD는 scaled linear schedule 사용
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_train_timesteps) ** 2

        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)  # alpha_bar_t

    def add_noise(self, x0, noise, t):
        """
        x0: (B, C, H, W) 원본 잠재 벡터
        noise: (B, C, H, W) 가우시안 노이즈
        t: (B,) 타임스텝 인덱스
        반환: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
        """
        device = x0.device
        alpha_bar = self.alphas_cumprod.to(device)[t]          # (B,)
        alpha_bar = alpha_bar.view(-1, 1, 1, 1)                 # 브로드캐스트용

        sqrt_alpha_bar = alpha_bar ** 0.5
        sqrt_one_minus_alpha_bar = (1 - alpha_bar) ** 0.5

        return sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise
```

### 단일 학습 스텝

```python
def train_step(batch, vae, clip, unet, scheduler, optimizer):
    """
    한 배치에 대한 학습 스텝.
    반환: loss (scalar tensor)
    """
    images, token_ids = batch                         # (B,3,H,W), (B,77)
    batch_size = images.shape[0]
    device = images.device

    # ── 1. 이미지 → 잠재 공간 (VAE, no grad) ───────────────────────────
    with torch.no_grad():
        # VAE encode: (B,3,512,512) → (B,4,64,64)
        # * 0.18215 는 SD가 사용하는 VAE 스케일링 상수
        latents = vae.encode(images).latent_dist.sample() * 0.18215

    # ── 2. 랜덤 타임스텝 샘플링 ────────────────────────────────────────
    t = torch.randint(0, scheduler.num_train_timesteps, (batch_size,), device=device)

    # ── 3. 노이즈 추가 (Forward Process) ──────────────────────────────
    noise = torch.randn_like(latents)               # (B,4,64,64)
    noisy_latents = scheduler.add_noise(latents, noise, t)  # (B,4,64,64)

    # ── 4. 텍스트 인코딩 (CLIP, no grad) ──────────────────────────────
    with torch.no_grad():
        # token_ids: (B, 77) → text_emb: (B, 77, 768)
        text_emb = clip(token_ids).last_hidden_state

    # ── 5. U-Net으로 노이즈 예측 ───────────────────────────────────────
    noise_pred = unet(noisy_latents, t, text_emb)   # (B,4,64,64)

    # ── 6. MSE Loss 계산 ───────────────────────────────────────────────
    loss = F.mse_loss(noise_pred, noise)

    # ── 7. 역전파 ──────────────────────────────────────────────────────
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss
```

---

## 4. EMA (Exponential Moving Average) 구현

### 왜 EMA를 사용하는가?

학습 중 모델 가중치는 매 스텝 업데이트되어 **진동(oscillation)**이 심합니다. EMA는 과거 가중치들의 지수 이동 평균을 유지하여, 추론 시 더 **안정적이고 매끄러운** 모델을 사용할 수 있게 합니다.

$$\theta_{EMA} \leftarrow \alpha \cdot \theta_{EMA} + (1-\alpha) \cdot \theta$$

- $\alpha$가 클수록 (예: 0.9999) 과거 값이 천천히 잊혀짐 → 더 smooth
- 일반적으로 $\alpha \in [0.9995, 0.9999]$ 사용

### EMA 클래스 구현

```python
import copy

class EMAModel:
    """
    U-Net 가중치의 Exponential Moving Average 유지.
    추론 시 EMA 가중치를 사용하면 더 안정적인 결과.
    """
    def __init__(self, model, decay=0.9999, update_after_step=100, update_every=10):
        """
        Args:
            model: 원본 U-Net 모델
            decay: EMA 감쇠율 (alpha)
            update_after_step: 이 스텝 이후부터 EMA 업데이트 시작
            update_every: N 스텝마다 한 번씩 EMA 업데이트
        """
        self.decay = decay
        self.update_after_step = update_after_step
        self.update_every = update_every
        self.step = 0

        # 원본 모델의 깊은 복사본 — EMA 가중치 저장용
        self.ema_model = copy.deepcopy(model)
        self.ema_model.requires_grad_(False)  # EMA 모델은 그래디언트 불필요
        self.ema_model.eval()

    def get_decay(self):
        """
        학습 초기에는 decay를 낮게 유지하여 빠르게 수렴.
        (warm-up EMA decay)
        """
        step = max(0, self.step - self.update_after_step - 1)
        value = 1 - (1 + step / 10) ** -1.0
        return min(self.decay, value)

    @torch.no_grad()
    def update(self, model):
        """
        학습 모델의 현재 가중치를 사용해 EMA 업데이트.
        train_step 이후 호출.
        """
        self.step += 1

        if self.step < self.update_after_step:
            # 초기에는 그냥 복사
            self.copy_params_from_model_to_ema(model)
            return

        if self.step % self.update_every != 0:
            return

        decay = self.get_decay()

        for ema_param, model_param in zip(
            self.ema_model.parameters(), model.parameters()
        ):
            # EMA 업데이트: theta_ema = decay * theta_ema + (1 - decay) * theta
            ema_param.data.mul_(decay).add_(model_param.data, alpha=1.0 - decay)

    def copy_params_from_model_to_ema(self, model):
        """EMA 모델을 현재 모델과 동일하게 복사"""
        for ema_param, model_param in zip(
            self.ema_model.parameters(), model.parameters()
        ):
            ema_param.data.copy_(model_param.data)

    def copy_params_from_ema_to_model(self, model):
        """
        임시로 EMA 가중치를 원본 모델에 적용.
        validation 시 사용 후 원복 필요.
        """
        for ema_param, model_param in zip(
            self.ema_model.parameters(), model.parameters()
        ):
            model_param.data.copy_(ema_param.data)

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict):
        self.ema_model.load_state_dict(state_dict)
```

### EMA 사용 방법

```python
# 초기화
ema = EMAModel(unet, decay=0.9999)

# 학습 루프 내
for step, batch in enumerate(dataloader):
    loss = train_step(batch, vae, clip, unet, scheduler, optimizer)
    ema.update(unet)  # 매 스텝 EMA 업데이트

# 검증(Validation) 시 EMA 가중치 사용
with torch.no_grad():
    # EMA 모델로 직접 추론
    noise_pred = ema.ema_model(noisy_latents, t, text_emb)
```

---

## 5. Mixed Precision Training (fp16)

### 왜 Mixed Precision을 사용하는가?

| 항목 | fp32 | fp16 |
|------|------|------|
| 메모리 | 4 bytes/param | 2 bytes/param (50% 절감) |
| 연산 속도 | baseline | ~2× 빠름 (Tensor Core 활용) |
| 수치 범위 | ±3.4e38 | ±65504 (제한적) |
| 정밀도 | 23비트 mantissa | 10비트 mantissa |

전략: **순전파는 fp16, 역전파 및 가중치 업데이트는 fp32**로 진행합니다.

### GradScaler를 사용한 구현

```python
from torch.cuda.amp import autocast, GradScaler

def train_with_amp(batch, vae, clip, unet, scheduler, optimizer, scaler):
    """
    Mixed Precision 학습 스텝.
    scaler: torch.cuda.amp.GradScaler 인스턴스
    """
    images, token_ids = batch
    batch_size = images.shape[0]
    device = images.device

    # VAE/CLIP 인코딩 (no grad이므로 autocast 내부여도 상관없음)
    with torch.no_grad():
        with autocast():
            latents = vae.encode(images).latent_dist.sample() * 0.18215
            text_emb = clip(token_ids).last_hidden_state

    # 노이즈 추가
    t = torch.randint(0, 1000, (batch_size,), device=device)
    noise = torch.randn_like(latents)
    noisy_latents = scheduler.add_noise(latents, noise, t)

    optimizer.zero_grad()

    # autocast 블록 안에서 순전파: fp16으로 연산
    with autocast():
        noise_pred = unet(noisy_latents, t, text_emb)
        loss = F.mse_loss(noise_pred, noise)

    # GradScaler: loss에 scale factor를 곱하여 fp16 underflow 방지
    # 역전파는 scaled loss로 수행
    scaler.scale(loss).backward()

    # Gradient clipping: unscale 후 clip
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)

    # optimizer step: 실제로는 unscaled gradient로 업데이트
    # NaN/Inf 감지 시 해당 스텝 skip
    scaler.step(optimizer)

    # 다음 스텝을 위해 scale factor 업데이트
    scaler.update()

    return loss


# 초기화
scaler = GradScaler(
    init_scale=2**16,    # 초기 loss scale
    growth_factor=2.0,   # overflow 없으면 scale 2배
    backoff_factor=0.5,  # overflow 감지 시 scale 0.5배
    growth_interval=2000 # N 스텝마다 growth 시도
)
```

### 흔한 문제점과 해결책

```python
# 문제 1: NaN 그래디언트
# 원인: fp16 overflow
# 해결: GradScaler가 자동으로 해당 스텝 skip

# 문제 2: Loss spike (갑자기 loss가 급등)
# 원인: 특정 배치에서 numerical instability
# 해결: gradient clipping (max_norm=1.0)

# 문제 3: LayerNorm / SoftMax는 fp32 필요
# 해결: autocast는 이런 연산을 자동으로 fp32로 실행

# 확인 방법: scale factor 모니터링
print(f"Loss scale: {scaler.get_scale():.0f}")
# scale이 계속 낮으면 (예: < 256) 모델에 수치 문제 있음
```

---

## 6. Gradient Checkpointing

### 아이디어: 메모리 vs 연산 트레이드오프

**일반 순전파**: 모든 중간 활성화(activation)를 메모리에 저장 → 역전파 시 사용  
**Gradient Checkpointing**: 중간 활성화를 저장하지 않고, 역전파 시 필요한 구간만 재연산

- 메모리: O(√L) 수준으로 감소 (L = 레이어 수)
- 연산: ~33% 증가 (재연산 비용)

### U-Net에서 Gradient Checkpointing 적용

```python
from torch.utils.checkpoint import checkpoint

class CheckpointedResBlock(nn.Module):
    """Gradient Checkpointing을 적용한 ResBlock"""
    def __init__(self, resblock, use_checkpoint=True):
        super().__init__()
        self.resblock = resblock
        self.use_checkpoint = use_checkpoint

    def forward(self, x, temb):
        if self.use_checkpoint and self.training:
            # checkpoint: 순전파 결과는 반환하되 중간 활성화는 저장 안 함
            # 역전파 시 해당 구간 재연산
            return checkpoint(self.resblock, x, temb, use_reentrant=False)
        else:
            return self.resblock(x, temb)


class CheckpointedAttentionBlock(nn.Module):
    """Attention Block에 Checkpointing 적용"""
    def __init__(self, attn_block, use_checkpoint=True):
        super().__init__()
        self.attn_block = attn_block
        self.use_checkpoint = use_checkpoint

    def forward(self, x, context):
        if self.use_checkpoint and self.training:
            return checkpoint(self.attn_block, x, context, use_reentrant=False)
        else:
            return self.attn_block(x, context)


def enable_gradient_checkpointing(unet):
    """
    U-Net의 모든 ResBlock과 AttentionBlock에 checkpointing 적용.
    모델 구조에 따라 적절히 수정 필요.
    """
    for name, module in unet.named_modules():
        if isinstance(module, ResBlock):
            # module을 CheckpointedResBlock으로 교체
            # (실제로는 parent module의 attribute를 교체해야 함)
            pass
    # 또는 모델 정의 시 use_checkpoint=True 플래그 사용 권장
```

### 실용적인 사용법

```python
# Hugging Face Diffusers 스타일
unet.enable_gradient_checkpointing()   # 내장 메서드 활용

# 수동으로 적용할 경우
def custom_forward(*inputs):
    return module(*inputs)

output = checkpoint(custom_forward, *inputs, use_reentrant=False)
# use_reentrant=False: 더 유연하고 메모리 효율적인 새 구현
```

---

## 7. v-prediction vs noise-prediction

### noise-prediction (기본)

기본 DDPM에서 U-Net은 노이즈 $\epsilon$을 예측합니다:

$$\mathcal{L}_{noise} = \mathbb{E}\left[\|\epsilon - \epsilon_\theta(x_t, t, c)\|^2\right]$$

### v-prediction

v-prediction에서는 **속도 벡터 $v_t$**를 예측합니다:

$$v_t = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,x_0$$

이는 노이즈와 원본 이미지의 선형 결합입니다.

Loss:
$$\mathcal{L}_{v} = \mathbb{E}\left[\|v_t - v_\theta(x_t, t, c)\|^2\right]$$

### 왜 v-prediction이 나은가?

| 상황 | noise-prediction | v-prediction |
|------|-----------------|--------------|
| 높은 노이즈 수준 (t → T) | $x_t \approx \epsilon$이므로 trivial | 안정적 |
| 낮은 노이즈 수준 (t → 0) | 안정적 | 안정적 |
| 수치 안정성 | 낮은 SNR에서 불안정 | 더 안정적 |

높은 타임스텝에서 $x_t$는 거의 순수 노이즈 $\approx \epsilon$이 됩니다. 이때 noise-prediction 목표는 trivial(자명)해져서 그래디언트가 거의 없습니다. v-prediction은 이 문제를 완화합니다.

### v-prediction 구현

```python
class VPredictionScheduler(DDPMScheduler):
    """v-prediction 목표를 사용하는 Scheduler"""

    def get_velocity(self, x0, noise, t):
        """
        v_t = sqrt(alpha_bar_t) * noise - sqrt(1 - alpha_bar_t) * x0
        """
        device = x0.device
        alpha_bar = self.alphas_cumprod.to(device)[t].view(-1, 1, 1, 1)
        sqrt_alpha_bar = alpha_bar ** 0.5
        sqrt_one_minus_alpha_bar = (1 - alpha_bar) ** 0.5
        return sqrt_alpha_bar * noise - sqrt_one_minus_alpha_bar * x0

    def predict_original(self, x_t, v_pred, t):
        """
        v-prediction으로부터 x0 복원:
        x0 = sqrt(alpha_bar_t) * x_t - sqrt(1 - alpha_bar_t) * v_pred
        """
        device = x_t.device
        alpha_bar = self.alphas_cumprod.to(device)[t].view(-1, 1, 1, 1)
        sqrt_alpha_bar = alpha_bar ** 0.5
        sqrt_one_minus_alpha_bar = (1 - alpha_bar) ** 0.5
        return sqrt_alpha_bar * x_t - sqrt_one_minus_alpha_bar * v_pred


def train_step_v_prediction(batch, vae, clip, unet, scheduler, optimizer):
    """v-prediction을 사용한 학습 스텝"""
    images, token_ids = batch
    batch_size = images.shape[0]
    device = images.device

    with torch.no_grad():
        latents = vae.encode(images).latent_dist.sample() * 0.18215
        text_emb = clip(token_ids).last_hidden_state

    t = torch.randint(0, scheduler.num_train_timesteps, (batch_size,), device=device)
    noise = torch.randn_like(latents)
    noisy_latents = scheduler.add_noise(latents, noise, t)

    # v-prediction 목표값 계산
    target = scheduler.get_velocity(latents, noise, t)  # (B, 4, 64, 64)

    optimizer.zero_grad()
    v_pred = unet(noisy_latents, t, text_emb)            # U-Net이 v를 예측
    loss = F.mse_loss(v_pred, target)
    loss.backward()
    optimizer.step()

    return loss
```

---

## 8. 완전한 학습 스크립트

```python
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


class TrainingConfig:
    # 데이터
    image_dir: str = "data/images"
    caption_dir: str = "data/captions"
    image_size: int = 512

    # 학습 하이퍼파라미터
    batch_size: int = 4
    learning_rate: float = 1e-4
    max_train_steps: int = 100_000
    warmup_steps: int = 500
    gradient_clip: float = 1.0

    # Mixed Precision
    use_amp: bool = True

    # Gradient Checkpointing
    gradient_checkpointing: bool = True

    # v-prediction
    prediction_type: str = "epsilon"  # "epsilon" or "v_prediction"

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.9999

    # 체크포인트
    output_dir: str = "checkpoints"
    save_every_n_steps: int = 5000
    validate_every_n_steps: int = 1000

    # 검증 프롬프트 (학습 중 샘플 생성용)
    validation_prompts: list = None

    def __post_init__(self):
        if self.validation_prompts is None:
            self.validation_prompts = [
                "a beautiful sunset over the ocean",
                "a cute cat sitting on a wooden table",
            ]


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    """Warmup 후 Cosine Annealing 스케줄러"""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)  # linear warmup
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * progress)).item())
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def generate_validation_samples(unet, vae, clip, tokenizer, scheduler,
                                  prompts, device, num_steps=50):
    """
    학습 중 검증용 이미지 생성 (간단한 DDPM 샘플링).
    """
    unet.eval()
    images = []

    for prompt in prompts:
        # 텍스트 인코딩
        tokens = tokenizer(
            [prompt, ""],  # conditional + unconditional (CFG용)
            padding="max_length",
            max_length=77,
            return_tensors="pt"
        ).input_ids.to(device)
        text_emb = clip(tokens).last_hidden_state  # (2, 77, 768)

        # 랜덤 노이즈에서 시작
        latent = torch.randn(1, 4, 64, 64, device=device)

        # 간단한 DDPM 역방향 샘플링 (50 스텝)
        timesteps = torch.linspace(999, 0, num_steps, dtype=torch.long, device=device)
        for i, t in enumerate(timesteps):
            t_batch = t.unsqueeze(0)
            latent_input = torch.cat([latent] * 2)  # CFG를 위해 복제

            with autocast():
                noise_pred = unet(latent_input, t_batch.expand(2), text_emb)

            # Classifier-Free Guidance (scale=7.5)
            noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + 7.5 * (noise_pred_cond - noise_pred_uncond)

            # 한 스텝 역방향 샘플링
            alpha_bar = scheduler.alphas_cumprod[t].to(device)
            alpha_bar_prev = (scheduler.alphas_cumprod[timesteps[i+1]].to(device)
                              if i < len(timesteps) - 1 else torch.tensor(1.0))

            # DDIM-style step (간략화)
            pred_x0 = (latent - (1 - alpha_bar) ** 0.5 * noise_pred) / (alpha_bar ** 0.5)
            pred_x0 = pred_x0.clamp(-1, 1)
            latent = alpha_bar_prev ** 0.5 * pred_x0 + (1 - alpha_bar_prev) ** 0.5 * noise_pred

        # VAE 디코딩
        decoded = vae.decode(latent / 0.18215).sample          # (1, 3, 512, 512)
        decoded = (decoded.clamp(-1, 1) + 1) / 2              # [0, 1]
        images.append(decoded.squeeze(0).cpu())

    unet.train()
    return images


def save_checkpoint(step, unet, ema, optimizer, scaler, scheduler_model, config, is_best=False):
    """학습 체크포인트 저장"""
    save_dir = Path(config.output_dir) / f"checkpoint-{step}"
    save_dir.mkdir(parents=True, exist_ok=True)

    # U-Net 가중치 저장
    torch.save(unet.state_dict(), save_dir / "unet.pt")

    # EMA 가중치 저장 (별도)
    if config.use_ema:
        torch.save(ema.state_dict(), save_dir / "unet_ema.pt")

    # 학습 상태 저장 (재시작용)
    torch.save({
        "step": step,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if config.use_amp else None,
        "lr_scheduler": scheduler_model.state_dict(),
    }, save_dir / "training_state.pt")

    logger.info(f"Checkpoint saved to {save_dir}")


def train(config, unet, vae, clip, tokenizer):
    """
    메인 학습 함수.

    Args:
        config: TrainingConfig 인스턴스
        unet: 학습할 U-Net 모델
        vae: 사전학습된 VAE (frozen)
        clip: 사전학습된 CLIP text encoder (frozen)
        tokenizer: CLIP tokenizer
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    # ── 모델 설정 ───────────────────────────────────────────────────────
    vae.eval().requires_grad_(False).to(device)
    clip.eval().requires_grad_(False).to(device)
    unet.train().to(device)

    if config.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
        logger.info("Gradient checkpointing enabled")

    # ── Scheduler ───────────────────────────────────────────────────────
    if config.prediction_type == "v_prediction":
        scheduler = VPredictionScheduler()
    else:
        scheduler = DDPMScheduler()

    # ── Optimizer ───────────────────────────────────────────────────────
    # AdamW with weight decay (bias와 norm 파라미터는 weight decay 제외)
    no_decay = ["bias", "layer_norm.weight", "group_norm.weight"]
    params = [
        {"params": [p for n, p in unet.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": 1e-2},
        {"params": [p for n, p in unet.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = AdamW(params, lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8)

    # ── LR Scheduler ────────────────────────────────────────────────────
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, config.warmup_steps, config.max_train_steps
    )

    # ── Mixed Precision ─────────────────────────────────────────────────
    scaler = GradScaler() if config.use_amp else None

    # ── EMA ─────────────────────────────────────────────────────────────
    ema = EMAModel(unet, decay=config.ema_decay) if config.use_ema else None

    # ── DataLoader ──────────────────────────────────────────────────────
    dataloader = create_dataloader(
        config.image_dir, config.caption_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
    )

    # ── 학습 루프 ────────────────────────────────────────────────────────
    global_step = 0
    running_loss = 0.0
    log_interval = 50

    logger.info(f"Starting training for {config.max_train_steps} steps")
    logger.info(f"Batch size: {config.batch_size}, LR: {config.learning_rate}")

    while global_step < config.max_train_steps:
        for batch in dataloader:
            if global_step >= config.max_train_steps:
                break

            images, token_ids = [x.to(device) for x in batch]

            # ── Forward & Loss ─────────────────────────────────────────
            with torch.no_grad():
                if config.use_amp:
                    with autocast():
                        latents = vae.encode(images).latent_dist.sample() * 0.18215
                        text_emb = clip(token_ids).last_hidden_state
                else:
                    latents = vae.encode(images).latent_dist.sample() * 0.18215
                    text_emb = clip(token_ids).last_hidden_state

            t = torch.randint(0, scheduler.num_train_timesteps,
                              (images.shape[0],), device=device)
            noise = torch.randn_like(latents)
            noisy_latents = scheduler.add_noise(latents, noise, t)

            optimizer.zero_grad()

            if config.use_amp:
                with autocast():
                    if config.prediction_type == "v_prediction":
                        v_pred = unet(noisy_latents, t, text_emb)
                        target = scheduler.get_velocity(latents, noise, t)
                    else:
                        noise_pred = unet(noisy_latents, t, text_emb)
                        target = noise
                        v_pred = noise_pred
                    loss = F.mse_loss(v_pred, target)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), config.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if config.prediction_type == "v_prediction":
                    v_pred = unet(noisy_latents, t, text_emb)
                    target = scheduler.get_velocity(latents, noise, t)
                else:
                    noise_pred = unet(noisy_latents, t, text_emb)
                    target = noise
                    noise_pred = noise_pred
                loss = F.mse_loss(
                    v_pred if config.prediction_type == "v_prediction" else noise_pred,
                    target
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(unet.parameters(), config.gradient_clip)
                optimizer.step()

            lr_scheduler.step()

            # ── EMA 업데이트 ───────────────────────────────────────────
            if ema is not None:
                ema.update(unet)

            # ── 로깅 ──────────────────────────────────────────────────
            running_loss += loss.item()
            global_step += 1

            if global_step % log_interval == 0:
                avg_loss = running_loss / log_interval
                lr = optimizer.param_groups[0]['lr']
                scale = scaler.get_scale() if scaler else 1.0
                logger.info(
                    f"Step {global_step}/{config.max_train_steps} | "
                    f"Loss: {avg_loss:.4f} | LR: {lr:.2e} | "
                    f"Loss Scale: {scale:.0f}"
                )
                running_loss = 0.0

            # ── 검증 샘플 생성 ─────────────────────────────────────────
            if global_step % config.validate_every_n_steps == 0:
                logger.info(f"Generating validation samples at step {global_step}...")
                val_images = generate_validation_samples(
                    ema.ema_model if ema else unet,
                    vae, clip, tokenizer, scheduler,
                    config.validation_prompts, device
                )
                # 이미지 저장
                val_dir = Path(config.output_dir) / "validation" / f"step-{global_step}"
                val_dir.mkdir(parents=True, exist_ok=True)
                from torchvision.utils import save_image
                for i, img in enumerate(val_images):
                    save_image(img, val_dir / f"sample_{i}.png")
                logger.info(f"Validation images saved to {val_dir}")

            # ── 체크포인트 저장 ────────────────────────────────────────
            if global_step % config.save_every_n_steps == 0:
                save_checkpoint(
                    global_step, unet, ema, optimizer, scaler, lr_scheduler, config
                )

    # 최종 체크포인트 저장
    save_checkpoint(global_step, unet, ema, optimizer, scaler, lr_scheduler, config)
    logger.info("Training complete!")


# ── 메인 진입점 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    from transformers import CLIPTextModel, CLIPTokenizer
    from diffusers import AutoencoderKL, UNet2DConditionModel

    config = TrainingConfig()
    config.__post_init__()

    # 사전학습 모델 로드 (VAE, CLIP)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
    clip = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")

    # U-Net 초기화 (처음부터 학습)
    unet = UNet2DConditionModel(
        sample_size=64,          # 64 = 512 / 8 (VAE downscale factor)
        in_channels=4,           # VAE latent channels
        out_channels=4,
        layers_per_block=2,
        block_out_channels=(320, 640, 1280, 1280),
        down_block_types=(
            "CrossAttnDownBlock2D", "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D", "DownBlock2D",
        ),
        up_block_types=(
            "UpBlock2D", "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D", "CrossAttnUpBlock2D",
        ),
        cross_attention_dim=768,  # CLIP hidden size
    )

    train(config, unet, vae, clip, tokenizer)
```

---

## 요약

| 기법 | 목적 | 핵심 |
|------|------|------|
| VAE/CLIP Frozen | 학습 안정성, 비용 절감 | U-Net만 학습 |
| EMA | 추론 안정성 | $\theta_{EMA} = \alpha\theta_{EMA} + (1-\alpha)\theta$ |
| Mixed Precision | 메모리 50% 절감, 2× 속도 | GradScaler로 overflow 방지 |
| Gradient Checkpointing | 메모리 절감 | 중간 활성화 재연산 |
| v-prediction | 고노이즈 수준 안정성 | $v_t = \sqrt{\bar\alpha}\epsilon - \sqrt{1-\bar\alpha}x_0$ |
| Cosine LR + Warmup | 안정적 수렴 | 초기 warmup 후 cosine decay |

다음 튜토리얼: [10. Fine-tuning (LoRA, DreamBooth, ControlNet)](10_finetuning.md)
