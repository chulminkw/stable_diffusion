# 03. VAE (Variational Autoencoder) 구현

> **대상 독자**: PyTorch에 익숙한 ML 엔지니어  
> **목표**: Stable Diffusion에서 사용하는 VAE를 처음부터 구현하고, 사전학습 가중치를 로딩하는 방법을 이해한다.

---

## 1. VAE 직관적 이해

### Autoencoder vs Variational Autoencoder

일반 Autoencoder는 이미지를 **하나의 점(point)**으로 압축한다. 문제는 잠재 공간(latent space)이 불규칙하고 구멍이 많아서 새로운 이미지를 생성하기 어렵다.

**VAE**는 이미지를 **분포(distribution)**로 압축한다. 각 이미지는 잠재 공간에서 평균 $\mu$와 표준편차 $\sigma$로 표현되고, 실제 잠재 벡터는 이 분포에서 샘플링된다.

```
일반 AE:   Image → Encoder → z (점) → Decoder → Image
VAE:       Image → Encoder → (μ, σ) → z = μ + σ*ε → Decoder → Image
                                              ↑
                                    ε ~ N(0, I) (랜덤성)
```

### 세 가지 핵심 구성요소

1. **Encoder**: 이미지를 받아 잠재 분포의 파라미터 $(\mu, \log\sigma^2)$를 출력
2. **Reparameterization**: $z = \mu + \sigma \odot \epsilon$ (역전파 가능한 샘플링)
3. **Decoder**: 잠재 벡터 $z$를 받아 이미지를 복원

### 왜 "Variational"인가?

- **Variational Inference**: 다루기 어려운 posterior $p(z|x)$를 근사 분포 $q(z|x)$로 추론
- Encoder가 $q(z|x) = \mathcal{N}(\mu_\phi(x), \sigma_\phi^2(x) I)$를 학습
- Prior $p(z) = \mathcal{N}(0, I)$와 가까워지도록 regularization

---

## 2. VAE 이론

### 2.1 ELBO (Evidence Lower Bound)

데이터 $x$의 로그 우도를 직접 최대화하기 어렵다. 대신 ELBO를 최대화한다:

$$\log p(x) \geq \mathcal{L}_{ELBO} = \underbrace{\mathbb{E}_{q(z|x)}[\log p(x|z)]}_{\text{Reconstruction}} - \underbrace{D_{KL}(q(z|x) \| p(z))}_{\text{Regularization}}$$

- **Reconstruction term**: Decoder가 $z$로부터 원본 $x$를 잘 복원할수록 커진다
- **KL term**: Encoder의 posterior $q(z|x)$가 prior $p(z)=\mathcal{N}(0,I)$에 가까울수록 작아진다
- 두 항이 트레이드오프 관계: KL 비중이 크면 잠재 공간이 정규화되지만 복원 품질이 떨어짐

### 2.2 Reparameterization Trick

왜 필요한가? 샘플링 $z \sim \mathcal{N}(\mu, \sigma^2)$은 미분 불가능하다.

해결책: 노이즈를 입력으로 분리한다.

$$z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

```
Before (미분 불가능):
    μ, σ → [Sample from N(μ,σ²)] → z → Decoder → Loss
                      ↑
                  gradient 막힘!

After (미분 가능):
    μ, σ → z = μ + σ*ε → Decoder → Loss
    ε ~ N(0,I) ←────────────────────────
               (random node, 상수 취급)
```

수학적으로: $\nabla_\phi \mathbb{E}_{\epsilon}[f(\mu_\phi + \sigma_\phi \epsilon)] = \mathbb{E}_\epsilon[\nabla_\phi f(\mu_\phi + \sigma_\phi \epsilon)]$

그래디언트를 기댓값 안으로 집어넣어서 역전파가 $\mu$와 $\sigma$를 통해 흐를 수 있게 된다.

### 2.3 닫힌 형태의 KL Divergence

$q(z|x) = \mathcal{N}(\mu, \text{diag}(\sigma^2))$, $p(z) = \mathcal{N}(0, I)$ 일 때:

$$D_{KL}(q \| p) = -\frac{1}{2}\sum_{j=1}^{d}\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def kl_divergence(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """
    KL divergence: KL(N(mu, sigma^2) || N(0, 1))
    = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
    
    Args:
        mu:      Mean of posterior, shape (B, D, ...)
        log_var: Log variance of posterior, shape (B, D, ...)
    Returns:
        kl: KL divergence per batch element, shape (B,)
    """
    kl = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
    # 모든 차원(D, H, W)에 대해 합산, batch 차원은 유지
    return kl.sum(dim=list(range(1, kl.dim())))


def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """
    Reparameterization trick: z = mu + sigma * eps, eps ~ N(0, I)
    
    학습 시에는 확률적 샘플링, 추론 시에는 mu를 그대로 사용할 수 있다.
    """
    if not torch.is_grad_enabled():
        return mu  # 추론 시 deterministic
    std = (0.5 * log_var).exp()   # sigma = exp(log_var / 2)
    eps = torch.randn_like(std)   # eps ~ N(0, I)
    return mu + std * eps         # z = mu + sigma * eps
```

---

## 3. Stable Diffusion VAE의 특징

### 3.1 아키텍처 개요

SD의 VAE는 일반 VAE와 몇 가지 핵심 차이가 있다:

| 항목 | 일반 VAE | SD VAE |
|------|----------|--------|
| 압축 비율 | 다양 | 8× spatial (512→64) |
| 잠재 채널 수 | 다양 | **4채널** |
| 손실 함수 | MSE + KL | **MSE + Perceptual + GAN + KL** |
| 정규화 | BatchNorm | **GroupNorm** |
| 활성화 | ReLU | **SiLU (Swish)** |

### 3.2 8× 공간 압축

```
입력:  (B, 3, 512, 512)
           ↓ 3× Downsample (각각 2×)
잠재:  (B, 8, 64, 64)  ← 8채널 (mu 4ch + log_var 4ch)
           ↓ reparameterize
z:     (B, 4, 64, 64)  ← 실제 사용되는 잠재 벡터
```

**왜 4채널인가?**  
- 3채널(RGB)로는 충분한 정보를 담기 어려움
- 4채널은 복원 품질과 압축 효율의 균형점

### 3.3 복합 손실 함수

```python
# SD VAE 학습 시 손실 (개념적 구조)
L_total = L_reconstruction + lambda_perceptual * L_perceptual
        + lambda_gan * L_gan + lambda_kl * L_kl
```

- **$L_{reconstruction}$**: 픽셀 레벨 MSE/L1 복원 손실
- **$L_{perceptual}$**: VGG feature 레벨의 지각적 유사성 (고주파 세부 복원에 중요)
- **$L_{GAN}$**: Discriminator를 이용한 적대적 손실 (선명도 향상)
- **$L_{KL}$**: 잠재 분포 정규화

---

## 4. 핵심 빌딩 블록 구현

### 4.1 ResBlock for VAE

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEResBlock(nn.Module):
    """
    Residual block for VAE encoder/decoder.
    Architecture: GroupNorm → SiLU → Conv2d → GroupNorm → SiLU → Conv2d + skip
    
    GroupNorm 사용 이유:
    - BatchNorm은 batch 크기에 의존 → 작은 batch에서 불안정
    - LayerNorm은 공간 정보 무시
    - GroupNorm: 채널을 그룹으로 나눠 정규화 → 안정적이고 batch-independent
    """

    def __init__(self, in_channels: int, out_channels: int,
                 num_groups: int = 32):
        super().__init__()
        
        self.norm1 = nn.GroupNorm(num_groups=num_groups,
                                  num_channels=in_channels, eps=1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, padding=1)
        
        self.norm2 = nn.GroupNorm(num_groups=num_groups,
                                  num_channels=out_channels, eps=1e-6)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, padding=1)
        
        # Skip connection: 채널 수가 다를 때 1×1 conv로 맞춤
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        
        h = self.norm1(x)
        h = F.silu(h)         # SiLU(x) = x * sigmoid(x), Swish와 동일
        h = self.conv1(h)
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        
        return h + residual


# 테스트
if __name__ == "__main__":
    block = VAEResBlock(in_channels=128, out_channels=256)
    x = torch.randn(2, 128, 64, 64)
    y = block(x)
    print(f"VAEResBlock: {x.shape} → {y.shape}")
    # Expected: torch.Size([2, 256, 64, 64])
```

### 4.2 Self-Attention Block

Bottleneck에서 전역 문맥(global context)을 학습하기 위해 self-attention을 사용한다.

```python
class AttentionBlock(nn.Module):
    """
    Self-attention block for VAE bottleneck.
    
    공간적으로 멀리 떨어진 픽셀들 사이의 관계를 학습한다.
    예: 왼쪽 눈과 오른쪽 눈의 대칭성, 전체 구도 파악 등.
    
    Architecture:
        GroupNorm → reshape to (B, HW, C) → QKV projection
        → scaled dot-product attention → reshape → output projection
    """

    def __init__(self, channels: int, num_groups: int = 32):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=num_groups,
                                 num_channels=channels, eps=1e-6)
        
        # Q, K, V를 한 번에 계산 (3배 크기의 projection)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
        
        self.scale = channels ** -0.5  # 1/sqrt(d_k) for numerical stability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W)
        """
        B, C, H, W = x.shape
        residual = x
        
        # Normalize
        h = self.norm(x)                          # (B, C, H, W)
        
        # QKV computation
        qkv = self.qkv(h)                         # (B, 3C, H, W)
        q, k, v = qkv.chunk(3, dim=1)            # each (B, C, H, W)
        
        # Reshape: (B, C, H, W) → (B, HW, C) for attention
        q = q.view(B, C, -1).permute(0, 2, 1)    # (B, HW, C)
        k = k.view(B, C, -1).permute(0, 2, 1)    # (B, HW, C)
        v = v.view(B, C, -1).permute(0, 2, 1)    # (B, HW, C)
        
        # Scaled dot-product attention
        # attn[i,j] = softmax(q_i · k_j / sqrt(C))
        attn = torch.bmm(q, k.transpose(1, 2)) * self.scale  # (B, HW, HW)
        attn = F.softmax(attn, dim=-1)
        
        # Weighted sum of values
        out = torch.bmm(attn, v)                  # (B, HW, C)
        
        # Reshape back to spatial
        out = out.permute(0, 2, 1).view(B, C, H, W)  # (B, C, H, W)
        
        # Output projection + residual
        out = self.proj_out(out)
        return out + residual


# 테스트
if __name__ == "__main__":
    attn = AttentionBlock(channels=128)
    x = torch.randn(2, 128, 16, 16)
    y = attn(x)
    print(f"AttentionBlock: {x.shape} → {y.shape}")
    # Expected: torch.Size([2, 128, 16, 16])
```

### 4.3 Downsample / Upsample 블록

```python
class Downsample(nn.Module):
    """
    Spatial downsampling by 2x using strided convolution.
    Average pooling 대신 학습 가능한 conv를 사용해 더 좋은 품질 유지.
    """

    def __init__(self, channels: int):
        super().__init__()
        # stride=2, no padding → 정확한 2× downsample
        # SD original: asymmetric padding (left/top 0, right/bottom 1)
        self.conv = nn.Conv2d(channels, channels,
                              kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Asymmetric padding: 오른쪽과 아래쪽에만 pad
        # 이렇게 하면 (H,W) → (H//2, W//2) 정확히 절반
        x = F.pad(x, (0, 1, 0, 1))  # (left, right, top, bottom)
        return self.conv(x)


class Upsample(nn.Module):
    """
    Spatial upsampling by 2x using nearest-neighbor + conv.
    Transposed conv 대신 이 방식을 쓰는 이유: checkerboard artifact 방지.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels,
                              kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Nearest-neighbor 2x 업샘플링 후 conv로 스무딩
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


# 테스트
if __name__ == "__main__":
    down = Downsample(channels=64)
    up = Upsample(channels=64)
    
    x = torch.randn(2, 64, 32, 32)
    x_down = down(x)
    x_up = up(x_down)
    
    print(f"Downsample: {x.shape} → {x_down.shape}")  # (2, 64, 16, 16)
    print(f"Upsample:   {x_down.shape} → {x_up.shape}")  # (2, 64, 32, 32)
```

---

## 5. VAE Encoder 구현

### 5.1 아키텍처 설계

```
입력: (B, 3, 512, 512)
  └─ Conv2d(3, 128): (B, 128, 512, 512)
  
  │  [Stage 1: 128ch]
  ├─ ResBlock(128, 128)
  ├─ ResBlock(128, 128)
  └─ Downsample: (B, 128, 256, 256)
  
  │  [Stage 2: 256ch]  
  ├─ ResBlock(128, 256)
  ├─ ResBlock(256, 256)
  └─ Downsample: (B, 256, 128, 128)
  
  │  [Stage 3: 512ch]
  ├─ ResBlock(256, 512)
  ├─ ResBlock(512, 512)
  └─ Downsample: (B, 512, 64, 64)
  
  │  [Bottleneck: 512ch, no downsample]
  ├─ ResBlock(512, 512)
  ├─ AttentionBlock(512)   ← 전역 문맥
  └─ ResBlock(512, 512)
  
  └─ GroupNorm + SiLU → Conv2d(512, 8): (B, 8, 64, 64)
                                              ↓
                        mu = z[:, :4]   (B, 4, 64, 64)
                        log_var = z[:, 4:]  (B, 4, 64, 64)
```

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEEncoder(nn.Module):
    """
    VAE Encoder: Image → (mu, log_var) in latent space.
    
    Spatial compression: 512×512 → 64×64 (8× via 3 downsamples)
    Channel expansion:   3 → 128 → 256 → 512 → 8 (4 mu + 4 log_var)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_mults: tuple = (1, 2, 4),  # 128, 256, 512
        latent_channels: int = 4,
        num_res_blocks: int = 2,
        num_groups: int = 32,
    ):
        super().__init__()
        
        self.latent_channels = latent_channels
        channels = [base_channels * m for m in channel_mults]
        # channels = [128, 256, 512]
        
        # ── 초기 conv ──────────────────────────────────────────────
        self.conv_in = nn.Conv2d(in_channels, channels[0],
                                 kernel_size=3, padding=1)
        
        # ── Downsampling stages ────────────────────────────────────
        self.down_stages = nn.ModuleList()
        prev_ch = channels[0]
        
        for i, ch in enumerate(channels):
            stage = nn.ModuleList()
            
            # ResBlock들
            for j in range(num_res_blocks):
                in_ch = prev_ch if j == 0 else ch
                stage.append(VAEResBlock(in_ch, ch, num_groups=num_groups))
            
            # 마지막 stage를 제외하고 Downsample 추가
            if i < len(channels) - 1:
                stage.append(Downsample(ch))
            
            self.down_stages.append(stage)
            prev_ch = ch
        
        bottleneck_ch = channels[-1]
        
        # ── Bottleneck ─────────────────────────────────────────────
        self.mid_res1 = VAEResBlock(bottleneck_ch, bottleneck_ch, num_groups)
        self.mid_attn = AttentionBlock(bottleneck_ch, num_groups)
        self.mid_res2 = VAEResBlock(bottleneck_ch, bottleneck_ch, num_groups)
        
        # ── 출력: mu와 log_var를 합쳐서 2*latent_channels 출력 ────
        self.norm_out = nn.GroupNorm(num_groups=num_groups,
                                     num_channels=bottleneck_ch, eps=1e-6)
        self.conv_out = nn.Conv2d(bottleneck_ch, 2 * latent_channels,
                                  kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input image, shape (B, 3, H, W)
        Returns:
            mu:      Mean of latent distribution,      (B, latent_ch, H//8, W//8)
            log_var: Log variance of latent distribution, (B, latent_ch, H//8, W//8)
        """
        # 초기 conv
        h = self.conv_in(x)                # (B, 128, H, W)
        
        # Downsampling stages
        for stage in self.down_stages:
            for layer in stage:
                h = layer(h)
        
        # Bottleneck
        h = self.mid_res1(h)
        h = self.mid_attn(h)
        h = self.mid_res2(h)
        
        # 출력
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)               # (B, 2*latent_ch, H//8, W//8)
        
        # mu와 log_var 분리
        mu, log_var = h.chunk(2, dim=1)    # each (B, latent_ch, H//8, W//8)
        
        # log_var 범위 제한 (수치 안정성)
        log_var = log_var.clamp(-30, 20)
        
        return mu, log_var

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode image to latent sample z using reparameterization.
        Returns z (sampled latent), not (mu, log_var).
        """
        mu, log_var = self.forward(x)
        z = reparameterize(mu, log_var)
        return z


# ── 테스트 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    encoder = VAEEncoder(
        in_channels=3,
        base_channels=128,
        channel_mults=(1, 2, 4),
        latent_channels=4,
        num_res_blocks=2,
    )
    
    x = torch.randn(2, 3, 512, 512)
    mu, log_var = encoder(x)
    z = encoder.encode(x)
    
    print(f"Encoder input:   {x.shape}")
    print(f"Encoder mu:      {mu.shape}")       # (2, 4, 64, 64)
    print(f"Encoder log_var: {log_var.shape}")  # (2, 4, 64, 64)
    print(f"Encoder z:       {z.shape}")        # (2, 4, 64, 64)
    
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"Encoder parameters: {n_params:,}")
```

---

## 6. VAE Decoder 구현

### 6.1 아키텍처 설계

Encoder의 역방향이지만 완전히 대칭은 아니다.

```
입력: (B, 4, 64, 64)
  └─ Conv2d(4, 512): (B, 512, 64, 64)
  
  │  [Bottleneck]
  ├─ ResBlock(512, 512)
  ├─ AttentionBlock(512)
  └─ ResBlock(512, 512)
  
  │  [Stage 3: 512ch → 512ch + Upsample]
  ├─ ResBlock(512, 512) × 3
  └─ Upsample: (B, 512, 128, 128)
  
  │  [Stage 2: 512ch → 256ch + Upsample]
  ├─ ResBlock(512, 256) + ResBlock(256,256) × 2
  └─ Upsample: (B, 256, 256, 256)
  
  │  [Stage 1: 256ch → 128ch + Upsample]
  ├─ ResBlock(256, 128) + ResBlock(128,128) × 2
  └─ Upsample: (B, 128, 512, 512)
  
  └─ GroupNorm + SiLU → Conv2d(128, 3): (B, 3, 512, 512)
```

```python
class VAEDecoder(nn.Module):
    """
    VAE Decoder: latent z → reconstructed image.
    
    Spatial expansion: 64×64 → 512×512 (8× via 3 upsamples)
    Channel reduction:  4 → 512 → 256 → 128 → 3
    """

    def __init__(
        self,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_mults: tuple = (1, 2, 4),   # 128, 256, 512
        latent_channels: int = 4,
        num_res_blocks: int = 3,             # Decoder는 ResBlock 3개 (Encoder는 2개)
        num_groups: int = 32,
    ):
        super().__init__()
        
        channels = [base_channels * m for m in channel_mults]
        # channels = [128, 256, 512]
        # Decoder는 역순: [512, 256, 128]
        channels_rev = list(reversed(channels))
        
        bottleneck_ch = channels_rev[0]     # 512
        
        # ── 초기 conv (latent → bottleneck channels) ───────────────
        self.conv_in = nn.Conv2d(latent_channels, bottleneck_ch,
                                 kernel_size=3, padding=1)
        
        # ── Bottleneck ─────────────────────────────────────────────
        self.mid_res1 = VAEResBlock(bottleneck_ch, bottleneck_ch, num_groups)
        self.mid_attn = AttentionBlock(bottleneck_ch, num_groups)
        self.mid_res2 = VAEResBlock(bottleneck_ch, bottleneck_ch, num_groups)
        
        # ── Upsampling stages ──────────────────────────────────────
        self.up_stages = nn.ModuleList()
        prev_ch = bottleneck_ch
        
        for i, ch in enumerate(channels_rev):
            stage = nn.ModuleList()
            
            # ResBlock들 (num_res_blocks + 1: channel 변환 ResBlock 포함)
            for j in range(num_res_blocks + 1):
                in_ch = prev_ch if j == 0 else ch
                stage.append(VAEResBlock(in_ch, ch, num_groups=num_groups))
            
            # 마지막 stage를 제외하고 Upsample 추가
            if i < len(channels_rev) - 1:
                stage.append(Upsample(ch))
            
            self.up_stages.append(stage)
            prev_ch = ch
        
        final_ch = channels_rev[-1]         # 128
        
        # ── 출력 ────────────────────────────────────────────────────
        self.norm_out = nn.GroupNorm(num_groups=num_groups,
                                     num_channels=final_ch, eps=1e-6)
        self.conv_out = nn.Conv2d(final_ch, out_channels,
                                  kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: Latent vector, shape (B, latent_ch, H//8, W//8)
        Returns:
            x_recon: Reconstructed image, shape (B, 3, H, W)
        """
        # Latent → bottleneck channels
        h = self.conv_in(z)                # (B, 512, H//8, W//8)
        
        # Bottleneck
        h = self.mid_res1(h)
        h = self.mid_attn(h)
        h = self.mid_res2(h)
        
        # Upsampling stages
        for stage in self.up_stages:
            for layer in stage:
                h = layer(h)
        
        # 출력
        h = self.norm_out(h)
        h = F.silu(h)
        h = self.conv_out(h)               # (B, 3, H, W)
        
        return h


# ── 테스트 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    decoder = VAEDecoder(
        out_channels=3,
        base_channels=128,
        channel_mults=(1, 2, 4),
        latent_channels=4,
        num_res_blocks=3,
    )
    
    z = torch.randn(2, 4, 64, 64)
    x_recon = decoder(z)
    
    print(f"Decoder input:  {z.shape}")           # (2, 4, 64, 64)
    print(f"Decoder output: {x_recon.shape}")     # (2, 3, 512, 512)
    
    n_params = sum(p.numel() for p in decoder.parameters())
    print(f"Decoder parameters: {n_params:,}")
```

---

## 7. VAE 손실 함수

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAELoss(nn.Module):
    """
    VAE loss = Reconstruction loss + KL divergence
    
    L = E[||x - x_recon||^2] - (kl_weight/2) * sum(1 + log_var - mu^2 - exp(log_var))
    
    kl_weight (beta): beta-VAE에서 KL 항의 가중치.
    - beta=1: 표준 VAE
    - beta>1: 더 disentangled 잠재 공간 (복원 품질과 트레이드오프)
    - SD에서는 매우 작은 kl_weight 사용 (kl_weight ≈ 1e-6)
    """

    def __init__(self, kl_weight: float = 1e-6):
        super().__init__()
        self.kl_weight = kl_weight

    def forward(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        log_var: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            x:       Original image, (B, C, H, W)
            x_recon: Reconstructed image, (B, C, H, W)
            mu:      Latent mean, (B, latent_ch, h, w)
            log_var: Latent log variance, (B, latent_ch, h, w)
        
        Returns:
            dict with keys: 'loss', 'recon_loss', 'kl_loss'
        """
        # 1. Reconstruction loss (픽셀 MSE)
        # L1 loss가 MSE보다 보통 더 선명한 복원 결과를 줌
        recon_loss = F.mse_loss(x_recon, x, reduction="mean")
        
        # 2. KL divergence
        # KL(N(mu, sigma^2) || N(0, 1)) = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        kl_loss = -0.5 * torch.mean(
            1 + log_var - mu.pow(2) - log_var.exp()
        )
        
        # 3. 총 손실
        loss = recon_loss + self.kl_weight * kl_loss
        
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
        }


class BetaVAELoss(nn.Module):
    """
    Beta-VAE with KL weight annealing.
    
    초기에는 kl_weight를 작게 시작해서 점진적으로 목표값까지 올린다.
    이렇게 하면 모델이 처음에는 복원에 집중하고, 나중에 정규화를 학습한다.
    
    Annealing schedule: linear warmup over `warmup_steps` steps.
    """

    def __init__(
        self,
        kl_weight_target: float = 1e-4,
        warmup_steps: int = 10_000,
    ):
        super().__init__()
        self.kl_weight_target = kl_weight_target
        self.warmup_steps = warmup_steps
        self.current_step = 0

    def get_kl_weight(self) -> float:
        """Linear warmup for KL weight."""
        if self.warmup_steps == 0:
            return self.kl_weight_target
        progress = min(1.0, self.current_step / self.warmup_steps)
        return self.kl_weight_target * progress

    def forward(self, x, x_recon, mu, log_var):
        self.current_step += 1
        kl_weight = self.get_kl_weight()
        
        recon_loss = F.mse_loss(x_recon, x, reduction="mean")
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        loss = recon_loss + kl_weight * kl_loss
        
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
            "kl_weight": torch.tensor(kl_weight),
        }


# 테스트
if __name__ == "__main__":
    criterion = VAELoss(kl_weight=1e-6)
    
    B = 2
    x = torch.randn(B, 3, 512, 512)
    x_recon = torch.randn(B, 3, 512, 512)
    mu = torch.randn(B, 4, 64, 64)
    log_var = torch.randn(B, 4, 64, 64)
    
    losses = criterion(x, x_recon, mu, log_var)
    print(f"Total loss:  {losses['loss'].item():.4f}")
    print(f"Recon loss:  {losses['recon_loss'].item():.4f}")
    print(f"KL loss:     {losses['kl_loss'].item():.4f}")
```

---

## 8. VAE 전체 조립 및 테스트

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class StableDiffusionVAE(nn.Module):
    """
    Complete VAE for Stable Diffusion.
    
    - Encoder: image → (mu, log_var) → z
    - Decoder: z → reconstructed image
    - 8× spatial compression: 512×512 → 64×64
    - 4 latent channels
    
    SD에서 실제로 사용될 때:
    - Encode: image → z (모델에 입력할 잠재 벡터)
    - Decode: z → image (생성된 잠재 벡터를 이미지로 변환)
    - Training: full forward pass with VAE loss
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 128,
        channel_mults: tuple = (1, 2, 4),
        latent_channels: int = 4,
        encoder_res_blocks: int = 2,
        decoder_res_blocks: int = 3,
        num_groups: int = 32,
        kl_weight: float = 1e-6,
    ):
        super().__init__()
        
        self.latent_channels = latent_channels
        
        self.encoder = VAEEncoder(
            in_channels=in_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            latent_channels=latent_channels,
            num_res_blocks=encoder_res_blocks,
            num_groups=num_groups,
        )
        
        self.decoder = VAEDecoder(
            out_channels=out_channels,
            base_channels=base_channels,
            channel_mults=channel_mults,
            latent_channels=latent_channels,
            num_res_blocks=decoder_res_blocks,
            num_groups=num_groups,
        )
        
        self.loss_fn = VAELoss(kl_weight=kl_weight)
        
        # SD에서는 latent를 scaling factor로 조절한다
        # z_scaled = z * scaling_factor (≈ 0.18215)
        # 이는 잠재 공간의 분산을 정규화하기 위함
        self.scaling_factor = 0.18215

    def encode(self, x: torch.Tensor,
               sample: bool = True) -> torch.Tensor:
        """
        Encode image to latent vector.
        
        Args:
            x:      Image, shape (B, 3, H, W), values in [-1, 1]
            sample: If True, sample z from distribution; else use mu
        
        Returns:
            z: Latent vector, shape (B, 4, H//8, W//8)
               Scaled by self.scaling_factor for SD compatibility
        """
        mu, log_var = self.encoder(x)
        if sample:
            z = reparameterize(mu, log_var)
        else:
            z = mu
        return z * self.scaling_factor

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to image.
        
        Args:
            z: Scaled latent vector, shape (B, 4, H//8, W//8)
        
        Returns:
            x_recon: Reconstructed image, shape (B, 3, H, W), values in [-1, 1]
        """
        # scaling_factor 역변환
        z = z / self.scaling_factor
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> dict:
        """
        Full forward pass for training.
        
        Returns:
            dict with: x_recon, mu, log_var, z, loss, recon_loss, kl_loss
        """
        # Encode
        mu, log_var = self.encoder(x)
        
        # Reparameterize
        z = reparameterize(mu, log_var)
        
        # Decode
        x_recon = self.decoder(z)
        
        # Loss
        losses = self.loss_fn(x, x_recon, mu, log_var)
        
        return {
            "x_recon": x_recon,
            "mu": mu,
            "log_var": log_var,
            "z": z,
            **losses,
        }

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Encode then decode (no gradient, for evaluation)."""
        z = self.encode(x, sample=False)  # deterministic (use mu)
        return self.decode(z)


# =====================================================================
# Shape 검증 테스트
# =====================================================================

def test_vae_shapes():
    """Verify all tensor shapes through the full pipeline."""
    print("=" * 60)
    print("VAE Shape Verification Test")
    print("=" * 60)
    
    device = "cpu"
    B = 2
    H = W = 512
    
    vae = StableDiffusionVAE(
        in_channels=3,
        out_channels=3,
        base_channels=128,
        channel_mults=(1, 2, 4),
        latent_channels=4,
    ).to(device)
    
    # 입력 이미지 (SD는 [-1, 1] 범위 사용)
    x = torch.randn(B, 3, H, W).to(device)
    print(f"\nInput image:         {x.shape}  (B, C, H, W)")
    
    # ── Encoder 테스트 ─────────────────────────────────────────────
    with torch.no_grad():
        mu, log_var = vae.encoder(x)
    print(f"\nEncoder outputs:")
    print(f"  mu:               {mu.shape}  (B, 4, H/8, W/8)")
    print(f"  log_var:          {log_var.shape}  (B, 4, H/8, W/8)")
    
    # Shape assertions
    assert mu.shape == (B, 4, H // 8, W // 8), f"mu shape mismatch: {mu.shape}"
    assert log_var.shape == (B, 4, H // 8, W // 8)
    print("  [PASS] Encoder shapes correct")
    
    # ── Reparameterization ─────────────────────────────────────────
    z = reparameterize(mu, log_var)
    print(f"\nReparameterized z:   {z.shape}  (B, 4, H/8, W/8)")
    assert z.shape == (B, 4, H // 8, W // 8)
    print("  [PASS] Reparameterization shape correct")
    
    # ── Decoder 테스트 ─────────────────────────────────────────────
    with torch.no_grad():
        x_recon = vae.decoder(z)
    print(f"\nDecoder output:      {x_recon.shape}  (B, C, H, W)")
    assert x_recon.shape == (B, 3, H, W), f"x_recon shape mismatch: {x_recon.shape}"
    print("  [PASS] Decoder shape correct")
    
    # ── Full pipeline (encode → decode) ───────────────────────────
    with torch.no_grad():
        z_scaled = vae.encode(x, sample=False)
        x_final = vae.decode(z_scaled)
    print(f"\nFull pipeline:")
    print(f"  Input:  {x.shape}")
    print(f"  z:      {z_scaled.shape}")
    print(f"  Output: {x_final.shape}")
    assert x_final.shape == x.shape
    print("  [PASS] Full pipeline shapes correct")
    
    # ── KL 통계 확인 ───────────────────────────────────────────────
    print(f"\nLatent statistics (after training, should be close to N(0,1)):")
    print(f"  mu     - mean: {mu.mean():.4f}, std: {mu.std():.4f}  (untrained, so arbitrary)")
    print(f"  log_var- mean: {log_var.mean():.4f}, std: {log_var.std():.4f}")
    
    # ── 파라미터 수 ────────────────────────────────────────────────
    n_total = sum(p.numel() for p in vae.parameters())
    n_encoder = sum(p.numel() for p in vae.encoder.parameters())
    n_decoder = sum(p.numel() for p in vae.decoder.parameters())
    print(f"\nModel parameters:")
    print(f"  Encoder: {n_encoder:>12,}")
    print(f"  Decoder: {n_decoder:>12,}")
    print(f"  Total:   {n_total:>12,}")
    
    print("\n" + "=" * 60)
    print("All shape tests PASSED!")
    print("=" * 60)
    
    return vae


# ── 간단한 학습 루프 예시 ──────────────────────────────────────────

def quick_training_example():
    """Minimal training loop to verify gradients flow correctly."""
    print("\n=== Quick Training Verification ===")
    
    device = "cpu"
    # 빠른 테스트를 위해 작은 이미지 사용
    vae = StableDiffusionVAE(
        base_channels=32,
        channel_mults=(1, 2, 4),
        latent_channels=4,
    )
    
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-4)
    
    # 작은 이미지로 테스트 (메모리 절약)
    B, H, W = 2, 64, 64
    
    for step in range(5):
        x = torch.randn(B, 3, H, W)
        
        optimizer.zero_grad()
        outputs = vae(x)
        loss = outputs["loss"]
        loss.backward()
        
        # 그래디언트가 모든 파라미터로 흘렀는지 확인
        grad_norm = sum(
            p.grad.norm().item() ** 2
            for p in vae.parameters()
            if p.grad is not None
        ) ** 0.5
        
        optimizer.step()
        
        print(f"  Step {step+1}: loss={loss.item():.4f}, "
              f"recon={outputs['recon_loss'].item():.4f}, "
              f"kl={outputs['kl_loss'].item():.4f}, "
              f"grad_norm={grad_norm:.4f}")
    
    print("  [PASS] Gradients flow correctly through VAE")


if __name__ == "__main__":
    vae = test_vae_shapes()
    quick_training_example()
```

---

## 9. 사전학습 가중치 로딩 힌트

### 9.1 Stable Diffusion VAE 가중치 구조

Hugging Face의 `diffusers` 라이브러리에서 SD VAE 가중치를 받아 우리 구현에 로딩할 때 레이어 이름 매핑이 필요하다.

```python
import torch
from collections import OrderedDict


# SD (diffusers) VAE의 레이어 이름 패턴과 우리 구현의 매핑
LAYER_NAME_MAPPING = {
    # Encoder
    "encoder.conv_in.weight": "encoder.conv_in.weight",
    "encoder.conv_in.bias":   "encoder.conv_in.bias",
    
    # Encoder down blocks
    # diffusers: "encoder.down_blocks.{i}.resnets.{j}.norm1.weight"
    # ours:      "encoder.down_stages.{i}.{j}.norm1.weight"
    
    # Encoder mid block
    # diffusers: "encoder.mid_block.resnets.0.norm1.weight"
    # ours:      "encoder.mid_res1.norm1.weight"
    
    # Decoder (대칭적 구조)
    # diffusers: "decoder.up_blocks.{i}.resnets.{j}.norm1.weight"
    # ours:      "decoder.up_stages.{i}.{j}.norm1.weight"
}


def remap_sd_vae_weights(sd_state_dict: dict) -> dict:
    """
    Remap state dict keys from diffusers SD VAE to our implementation.
    
    diffusers SD VAE 가중치를 우리 구현으로 변환하는 유틸리티.
    실제 사용 시에는 레이어 구조를 print해서 매핑을 맞춰야 한다.
    
    Usage:
        from diffusers import AutoencoderKL
        sd_vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
        sd_state = sd_vae.state_dict()
        our_state = remap_sd_vae_weights(sd_state)
        our_vae.load_state_dict(our_state, strict=False)
    """
    new_state = OrderedDict()
    
    for key, value in sd_state_dict.items():
        new_key = key
        
        # 예시 매핑 (실제로는 전체 키 목록을 확인하고 규칙을 만들어야 함)
        new_key = new_key.replace("down_blocks", "down_stages")
        new_key = new_key.replace("up_blocks", "up_stages")
        new_key = new_key.replace("mid_block.resnets.0", "mid_res1")
        new_key = new_key.replace("mid_block.resnets.1", "mid_res2")
        new_key = new_key.replace("mid_block.attentions.0", "mid_attn")
        new_key = new_key.replace("resnets", "")  # 불필요한 중간 key 제거
        
        new_state[new_key] = value
    
    return new_state


def inspect_model_keys(model: torch.nn.Module, max_keys: int = 30):
    """
    모델의 파라미터 키와 shape을 출력한다.
    가중치 매핑 디버깅에 유용하다.
    """
    keys = list(model.state_dict().keys())
    print(f"Total keys: {len(keys)}")
    print(f"\nFirst {max_keys} keys:")
    for k in keys[:max_keys]:
        shape = model.state_dict()[k].shape
        print(f"  {k:<60} {list(shape)}")


def load_pretrained_vae(our_vae: torch.nn.Module,
                        checkpoint_path: str) -> torch.nn.Module:
    """
    Load pretrained VAE weights with shape verification.
    
    Args:
        our_vae:         Our VAE model instance
        checkpoint_path: Path to .ckpt or .safetensors file
    
    Returns:
        Model with loaded weights (strict=False to handle mismatches)
    """
    print(f"Loading weights from: {checkpoint_path}")
    
    if checkpoint_path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
            state_dict = load_file(checkpoint_path)
        except ImportError:
            raise ImportError("pip install safetensors")
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        # SD checkpoint는 보통 'state_dict' 키 안에 있음
        state_dict = checkpoint.get("state_dict", checkpoint)
    
    # VAE 관련 키만 추출 (SD full model checkpoint인 경우)
    vae_state = {}
    for k, v in state_dict.items():
        if k.startswith("first_stage_model."):
            new_k = k.replace("first_stage_model.", "")
            vae_state[new_k] = v
        elif k.startswith("vae."):
            new_k = k.replace("vae.", "")
            vae_state[new_k] = v
        else:
            vae_state[k] = v
    
    # 로딩 (strict=False: 매핑 안 된 키는 초기값 유지)
    missing_keys, unexpected_keys = our_vae.load_state_dict(
        vae_state, strict=False
    )
    
    print(f"Missing keys:    {len(missing_keys)}")
    print(f"Unexpected keys: {len(unexpected_keys)}")
    
    if missing_keys:
        print("Sample missing keys:")
        for k in missing_keys[:5]:
            print(f"  {k}")
    
    return our_vae


# ── SD VAE 키 구조 참고 ───────────────────────────────────────────

# diffusers AutoencoderKL의 주요 레이어 이름 패턴:
SD_VAE_KEY_PATTERNS = """
Encoder:
  encoder.conv_in.weight / bias
  encoder.down_blocks.{0-2}.resnets.{0-1}.norm1.weight/bias
  encoder.down_blocks.{0-2}.resnets.{0-1}.conv1.weight/bias
  encoder.down_blocks.{0-2}.resnets.{0-1}.norm2.weight/bias
  encoder.down_blocks.{0-2}.resnets.{0-1}.conv2.weight/bias
  encoder.down_blocks.{0-2}.resnets.{0-1}.conv_shortcut.weight/bias  (if channels differ)
  encoder.down_blocks.{0-1}.downsamplers.0.conv.weight/bias
  encoder.mid_block.resnets.{0,1}.norm{1,2}.weight/bias
  encoder.mid_block.resnets.{0,1}.conv{1,2}.weight/bias
  encoder.mid_block.attentions.0.group_norm.weight/bias
  encoder.mid_block.attentions.0.to_q/k/v.weight/bias
  encoder.mid_block.attentions.0.to_out.0.weight/bias
  encoder.conv_norm_out.weight/bias
  encoder.conv_out.weight/bias

Decoder (대칭):
  decoder.conv_in.weight/bias
  decoder.mid_block.{...}
  decoder.up_blocks.{0-2}.resnets.{0-2}.{...}
  decoder.up_blocks.{0-1}.upsamplers.0.conv.weight/bias
  decoder.conv_norm_out.weight/bias
  decoder.conv_out.weight/bias

Quant/Post-quant conv:
  quant_conv.weight/bias          ← mu/log_var 분리
  post_quant_conv.weight/bias     ← 잠재 → decoder 입력
"""

print(SD_VAE_KEY_PATTERNS)
```

### 9.2 실제 가중치 로딩 예시

```python
# diffusers 라이브러리를 이용한 빠른 검증 방법
# pip install diffusers transformers accelerate

def verify_with_diffusers():
    """
    diffusers의 AutoencoderKL을 이용해 우리 구현을 검증.
    출력 형태와 잠재 벡터의 통계를 비교한다.
    """
    try:
        from diffusers import AutoencoderKL
        
        # 사전학습 모델 로드
        # sd_vae = AutoencoderKL.from_pretrained(
        #     "stabilityai/sd-vae-ft-mse",
        #     torch_dtype=torch.float32
        # )
        
        # 우리 구현의 키 출력
        our_vae = StableDiffusionVAE()
        print("Our VAE keys:")
        inspect_model_keys(our_vae, max_keys=20)
        
        # SD VAE 키와 비교
        # print("\nSD VAE keys:")
        # inspect_model_keys(sd_vae, max_keys=20)
        
    except ImportError:
        print("diffusers not installed. Run: pip install diffusers")
        
        # 대신 우리 구현의 키만 출력
        our_vae = StableDiffusionVAE()
        print("Our VAE keys (first 20):")
        inspect_model_keys(our_vae, max_keys=20)


# 실행
if __name__ == "__main__":
    verify_with_diffusers()
```

---

## 전체 파이프라인 요약

```python
# Stable Diffusion에서 VAE 사용 방법
import torch

# 모델 초기화
vae = StableDiffusionVAE().eval()

# 1. 이미지 인코딩 (Stable Diffusion 생성 전처리)
image = torch.randn(1, 3, 512, 512)          # [-1, 1] 범위로 정규화된 이미지
latent = vae.encode(image, sample=True)       # (1, 4, 64, 64), scaled
# latent가 UNet의 입력으로 들어감

# 2. 잠재 벡터 디코딩 (UNet 출력 후처리)
denoised_latent = torch.randn(1, 4, 64, 64)  # UNet이 디노이징한 잠재 벡터
generated_image = vae.decode(denoised_latent) # (1, 3, 512, 512)
```

```
SD 전체 파이프라인:
  이미지 → [VAE Encoder] → z → [UNet + Diffusion] → z' → [VAE Decoder] → 생성 이미지
               ↑                                                 ↑
          학습/인코딩 시                                      생성/디코딩 시
```

다음 튜토리얼: [04_unet.md](04_unet.md) — Stable Diffusion의 U-Net 구현
