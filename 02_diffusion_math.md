# 02. Diffusion Model 수학적 기초

> **대상 독자**: PyTorch에 익숙한 ML 엔지니어  
> **목표**: Diffusion model의 모든 수식을 이해하고, 직접 PyTorch로 구현한다.

---

## 1. 직관적 이해: 노이즈를 더하고 빼는 과정

### 아날로지: 사진을 찢어서 원본 복원하기

고해상도 사진을 천천히 노이즈로 덮는다고 상상해보자. 처음에는 원본이 보이지만, 단계를 거듭할수록 순수한 가우시안 노이즈에 가까워진다. 이것이 **Forward Process**다.

Diffusion model의 핵심 아이디어는 반대 방향이다. 순수한 노이즈에서 시작해서 조금씩 노이즈를 제거하면 의미 있는 이미지를 만들 수 있다는 것이다. 이것이 **Reverse Process**다.

```
Forward Process (학습 시 사용):
x_0 (원본 이미지) → x_1 → x_2 → ... → x_T (순수 노이즈)

Reverse Process (생성 시 사용):
x_T (순수 노이즈) → x_{T-1} → ... → x_1 → x_0 (생성된 이미지)
```

핵심 통찰:
- **Forward process**는 수식으로 정확하게 정의된다 (파라미터 학습 불필요).
- **Reverse process**는 신경망이 학습한다 (노이즈를 예측하도록).
- 학습 목표: 각 타임스텝에서 "어떤 노이즈가 더해졌는지" 예측하기.

---

## 2. Forward Process (노이즈 추가)

### 2.1 Markov Chain 정의

Forward process는 Markov chain이다. 현재 상태 $x_t$는 오직 이전 상태 $x_{t-1}$에만 의존한다.

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t;\ \sqrt{1-\beta_t}\, x_{t-1},\ \beta_t I)$$

- $\beta_t$: 타임스텝 $t$에서의 노이즈 스케줄 (매우 작은 양수)
- $\sqrt{1-\beta_t}$: 이전 신호를 얼마나 유지할지 (signal scaling)
- $\beta_t I$: 추가되는 노이즈의 분산

### 2.2 Reparameterization

가우시안 샘플링을 reparameterization trick으로 표현하면:

$$x_t = \sqrt{1-\beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

### 2.3 Closed-form (핵심 인사이트!)

매 스텝마다 반복적으로 노이즈를 추가하면 느리다. $x_0$에서 직접 $x_t$를 계산할 수 있다.

$\alpha_t = 1 - \beta_t$, $\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$ 로 정의하면:

$$\boxed{q(x_t | x_0) = \mathcal{N}(x_t;\ \sqrt{\bar\alpha_t}\, x_0,\ (1-\bar\alpha_t) I)}$$

따라서:
$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

이 식이 학습에서 매우 중요하다. 임의의 타임스텝 $t$에서의 노이즈 이미지를 **단 한 번의 연산**으로 만들 수 있다.

**유도 스케치** (귀납법):
- $t=1$: $x_1 = \sqrt{\alpha_1} x_0 + \sqrt{1-\alpha_1}\epsilon_1$
- $t=2$: $x_2 = \sqrt{\alpha_2} x_1 + \sqrt{1-\alpha_2}\epsilon_2$
  $= \sqrt{\alpha_2\alpha_1} x_0 + \sqrt{\alpha_2(1-\alpha_1)}\epsilon_1 + \sqrt{1-\alpha_2}\epsilon_2$
  
  두 가우시안의 합은 가우시안: $\mathcal{N}(0, \alpha_2(1-\alpha_1) + (1-\alpha_2)) = \mathcal{N}(0, 1-\alpha_1\alpha_2)$
  
  따라서 $x_2 = \sqrt{\bar\alpha_2} x_0 + \sqrt{1-\bar\alpha_2}\epsilon$

### 2.4 PyTorch 구현

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

def get_linear_schedule(T=1000, beta_start=1e-4, beta_end=0.02):
    """Linear noise schedule: beta_t linearly from beta_start to beta_end."""
    betas = torch.linspace(beta_start, beta_end, T)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)  # cumulative product
    return betas, alphas, alpha_bars

# 스케줄 계산
T = 1000
betas, alphas, alpha_bars = get_linear_schedule(T)

def add_noise(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor,
              alpha_bars: torch.Tensor) -> torch.Tensor:
    """
    Closed-form forward process: x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
    
    Args:
        x0:         Clean image, shape (B, C, H, W)
        t:          Timestep indices, shape (B,), values in [0, T-1]
        noise:      Gaussian noise, same shape as x0
        alpha_bars: Precomputed cumulative products, shape (T,)
    
    Returns:
        x_t: Noisy image at timestep t, same shape as x0
    """
    # alpha_bar_t를 x0과 같은 shape으로 reshape
    # t shape: (B,) → alpha_bar_t shape: (B, 1, 1, 1) for broadcasting
    ab_t = alpha_bars[t].view(-1, 1, 1, 1)  # (B, 1, 1, 1)
    
    sqrt_ab_t = ab_t.sqrt()                  # sqrt(alpha_bar_t)
    sqrt_one_minus_ab_t = (1.0 - ab_t).sqrt()  # sqrt(1 - alpha_bar_t)
    
    return sqrt_ab_t * x0 + sqrt_one_minus_ab_t * noise


# --- 테스트 ---
B, C, H, W = 4, 3, 32, 32
x0 = torch.randn(B, C, H, W)
t = torch.randint(0, T, (B,))
noise = torch.randn_like(x0)

x_t = add_noise(x0, t, noise, alpha_bars)
print(f"x0 shape: {x0.shape}")
print(f"t: {t}")
print(f"x_t shape: {x_t.shape}")
print(f"x_t mean: {x_t.mean():.4f}, std: {x_t.std():.4f}")

# t=0 에서는 x0에 가까워야 하고, t=T-1 에서는 노이즈에 가까워야 한다
t_early = torch.zeros(B, dtype=torch.long)
t_late = torch.full((B,), T - 1, dtype=torch.long)

x_early = add_noise(x0, t_early, noise, alpha_bars)
x_late = add_noise(x0, t_late, noise, alpha_bars)

print(f"\nt=0  → x0과의 MSE: {((x_early - x0)**2).mean():.6f}  (거의 0이어야 함)")
print(f"t=T-1 → noise와의 MSE: {((x_late - noise)**2).mean():.6f}  (거의 0이어야 함)")
```

---

## 3. Noise Schedule 구현

### 3.1 Linear Schedule

$$\beta_t = \beta_1 + \frac{t-1}{T-1}(\beta_T - \beta_1), \quad \beta_1 = 10^{-4},\ \beta_T = 0.02$$

단순하지만 효과적. 초기 DDPM 논문에서 사용.

### 3.2 Cosine Schedule

Linear schedule의 문제: 초반부에 너무 빨리 신호가 손상된다. Cosine schedule은 이를 보완한다.

$$\bar\alpha_t = \frac{f(t)}{f(0)}, \quad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s} \cdot \frac{\pi}{2}\right)$$

$s = 0.008$ (small offset to prevent $\beta_t$ from being too small near $t=0$)

```python
import torch
import matplotlib.pyplot as plt
import math


def get_linear_schedule(T=1000, beta_start=1e-4, beta_end=0.02):
    """Linear beta schedule from DDPM paper."""
    betas = torch.linspace(beta_start, beta_end, T)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


def get_cosine_schedule(T=1000, s=0.008):
    """
    Cosine schedule from Improved DDPM (Nichol & Dhariwal, 2021).
    alpha_bar_t = cos^2((t/T + s) / (1 + s) * pi/2) / cos^2(s / (1+s) * pi/2)
    """
    steps = torch.arange(T + 1, dtype=torch.float64)
    
    # f(t) = cos^2(...)
    f_t = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
    
    # alpha_bar_t = f(t) / f(0)
    alpha_bars = f_t / f_t[0]
    alpha_bars = alpha_bars[1:]  # shape (T,), index 0 corresponds to t=1
    
    # alpha_bar에서 betas 역산
    alpha_bars_padded = torch.cat([torch.tensor([1.0]), alpha_bars])
    betas = 1 - alpha_bars_padded[1:] / alpha_bars_padded[:-1]
    betas = betas.clamp(0, 0.999).float()
    
    alphas = 1.0 - betas
    alpha_bars = alpha_bars.float()
    
    return betas, alphas, alpha_bars


# --- 두 스케줄 비교 시각화 ---
T = 1000
lin_betas, lin_alphas, lin_ab = get_linear_schedule(T)
cos_betas, cos_alphas, cos_ab = get_cosine_schedule(T)

t_range = torch.arange(T).float()

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Noise Schedule Comparison", fontsize=14)

# alpha_bar_t
axes[0, 0].plot(lin_ab.numpy(), label="Linear", color="blue")
axes[0, 0].plot(cos_ab.numpy(), label="Cosine", color="orange")
axes[0, 0].set_title(r"$\bar{\alpha}_t$ (Signal Retention)")
axes[0, 0].set_xlabel("Timestep t")
axes[0, 0].legend()
axes[0, 0].grid(True)

# sqrt(alpha_bar_t) — x0의 계수
axes[0, 1].plot(lin_ab.sqrt().numpy(), label="Linear", color="blue")
axes[0, 1].plot(cos_ab.sqrt().numpy(), label="Cosine", color="orange")
axes[0, 1].set_title(r"$\sqrt{\bar{\alpha}_t}$ (x0 coefficient)")
axes[0, 1].set_xlabel("Timestep t")
axes[0, 1].legend()
axes[0, 1].grid(True)

# sqrt(1 - alpha_bar_t) — noise의 계수
axes[0, 2].plot((1 - lin_ab).sqrt().numpy(), label="Linear", color="blue")
axes[0, 2].plot((1 - cos_ab).sqrt().numpy(), label="Cosine", color="orange")
axes[0, 2].set_title(r"$\sqrt{1 - \bar{\alpha}_t}$ (Noise coefficient)")
axes[0, 2].set_xlabel("Timestep t")
axes[0, 2].legend()
axes[0, 2].grid(True)

# beta_t
axes[1, 0].plot(lin_betas.numpy(), label="Linear", color="blue")
axes[1, 0].plot(cos_betas.numpy(), label="Cosine", color="orange")
axes[1, 0].set_title(r"$\beta_t$ (Noise Schedule)")
axes[1, 0].set_xlabel("Timestep t")
axes[1, 0].legend()
axes[1, 0].grid(True)

# Signal-to-Noise Ratio (SNR) = alpha_bar / (1 - alpha_bar)
lin_snr = lin_ab / (1 - lin_ab + 1e-8)
cos_snr = cos_ab / (1 - cos_ab + 1e-8)
axes[1, 1].semilogy(lin_snr.numpy(), label="Linear", color="blue")
axes[1, 1].semilogy(cos_snr.numpy(), label="Cosine", color="orange")
axes[1, 1].set_title("SNR = ᾱ / (1 - ᾱ) [log scale]")
axes[1, 1].set_xlabel("Timestep t")
axes[1, 1].legend()
axes[1, 1].grid(True)

# 마지막 subplot: alpha_bar의 변화율 (노이즈가 추가되는 속도)
lin_rate = -torch.diff(lin_ab)
cos_rate = -torch.diff(cos_ab)
axes[1, 2].plot(lin_rate.numpy(), label="Linear", color="blue")
axes[1, 2].plot(cos_rate.numpy(), label="Cosine", color="orange")
axes[1, 2].set_title(r"$-\Delta\bar{\alpha}_t$ (Rate of Noise Addition)")
axes[1, 2].set_xlabel("Timestep t")
axes[1, 2].legend()
axes[1, 2].grid(True)

plt.tight_layout()
plt.savefig("noise_schedules.png", dpi=100, bbox_inches="tight")
plt.show()
print("Saved: noise_schedules.png")

# 주요 통계 출력
print("\n=== Linear Schedule ===")
print(f"  alpha_bar at t=100:  {lin_ab[99]:.4f}")
print(f"  alpha_bar at t=500:  {lin_ab[499]:.4f}")
print(f"  alpha_bar at t=999:  {lin_ab[999]:.6f}")

print("\n=== Cosine Schedule ===")
print(f"  alpha_bar at t=100:  {cos_ab[99]:.4f}")
print(f"  alpha_bar at t=500:  {cos_ab[499]:.4f}")
print(f"  alpha_bar at t=999:  {cos_ab[999]:.6f}")
```

**Cosine vs Linear 핵심 차이**:
- Linear: 초반에 너무 빨리 신호가 손상됨 (t=100에서 이미 많이 노이즈가 됨)
- Cosine: S자 곡선처럼 부드럽게 신호 감소. 초반/후반에 변화가 느리고 중간에 빠름
- 대부분의 최신 모델은 cosine schedule 사용

---

## 4. Reverse Process (노이즈 제거)

### 4.1 수식 정의

Reverse process는 신경망 $\epsilon_\theta$로 파라미터화된다:

$$p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{t-1};\ \mu_\theta(x_t, t),\ \Sigma_\theta(x_t, t))$$

### 4.2 Posterior Mean 공식

Bayes 정리와 가우시안 분포의 성질을 이용하면, posterior mean을 다음과 같이 표현할 수 있다:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\!\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\right)$$

**직관적 이해**:
- 현재 노이즈 이미지 $x_t$에서 시작
- 신경망이 예측한 노이즈 $\epsilon_\theta(x_t, t)$를 빼기
- $\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}$ 는 스케일링 팩터

### 4.3 왜 $x_0$가 아닌 $\epsilon$을 예측하는가?

두 가지 선택지:
1. $x_0$를 직접 예측: $\hat{x}_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\epsilon_\theta}{\sqrt{\bar\alpha_t}}$
2. 노이즈 $\epsilon$을 예측 (DDPM이 선택한 방식)

$\epsilon$을 예측하는 이유:
- 모든 타임스텝에서 타겟의 스케일이 $\mathcal{N}(0,1)$로 일정하다.
- $x_0$를 예측하면 타임스텝마다 스케일이 달라져 학습이 불안정해진다.
- 경험적으로 $\epsilon$ 예측이 더 좋은 샘플 품질을 보인다.

```python
import torch


def reverse_step(x_t: torch.Tensor, t: int, eps_pred: torch.Tensor,
                 betas: torch.Tensor, alphas: torch.Tensor,
                 alpha_bars: torch.Tensor,
                 add_noise: bool = True) -> torch.Tensor:
    """
    DDPM reverse step: x_{t-1} ~ p_theta(x_{t-1} | x_t)
    
    Args:
        x_t:       Noisy image at timestep t, shape (B, C, H, W)
        t:         Current timestep (scalar int)
        eps_pred:  Predicted noise from neural network, same shape as x_t
        betas:     Noise schedule betas, shape (T,)
        alphas:    1 - betas, shape (T,)
        alpha_bars: Cumulative product of alphas, shape (T,)
        add_noise: Whether to add stochastic noise (False for final step t=0)
    
    Returns:
        x_{t-1}: Less noisy image, same shape as x_t
    """
    beta_t = betas[t]
    alpha_t = alphas[t]
    alpha_bar_t = alpha_bars[t]
    
    # Posterior mean: mu_theta(x_t, t)
    coef = beta_t / (1 - alpha_bar_t).sqrt()
    mean = (1.0 / alpha_t.sqrt()) * (x_t - coef * eps_pred)
    
    if not add_noise or t == 0:
        return mean
    
    # Posterior variance
    # DDPM 논문에서는 beta_t를 variance로 사용 (upper bound)
    # 또는 beta_tilde = beta_t * (1 - alpha_bars[t-1]) / (1 - alpha_bar_t) 사용
    if t > 0:
        alpha_bar_prev = alpha_bars[t - 1]
        # beta_tilde: true posterior variance
        beta_tilde = beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t)
        variance = beta_tilde
    else:
        variance = beta_t
    
    noise = torch.randn_like(x_t)
    return mean + variance.sqrt() * noise


@torch.no_grad()
def ddpm_sample(model, shape, T, betas, alphas, alpha_bars, device):
    """
    Full DDPM sampling loop: x_T ~ N(0,I) → x_0
    
    Args:
        model:  Noise prediction model (x_t, t) -> eps_pred
        shape:  Output shape, e.g. (B, C, H, W)
        T:      Total timesteps
    
    Returns:
        x_0: Generated samples
    """
    # 순수 가우시안 노이즈에서 시작
    x = torch.randn(shape, device=device)
    
    for t in reversed(range(T)):
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        eps_pred = model(x, t_batch)
        x = reverse_step(x, t, eps_pred, betas, alphas, alpha_bars,
                         add_noise=(t > 0))
    
    return x
```

---

## 5. Loss Function 유도 (ELBO → Simplified)

### 5.1 Full ELBO 전개

Diffusion model의 학습 목표는 negative log-likelihood를 최소화하는 것이다.

$$\mathcal{L} = -\mathbb{E}_{q}[\log p_\theta(x_0)] \leq \mathcal{L}_{ELBO}$$

ELBO를 전개하면:

$$\mathcal{L}_{ELBO} = \underbrace{D_{KL}(q(x_T|x_0) \| p(x_T))}_{\mathcal{L}_T\ (\text{상수, 학습 불필요})} + \sum_{t=2}^{T} \underbrace{D_{KL}(q(x_{t-1}|x_t,x_0) \| p_\theta(x_{t-1}|x_t))}_{\mathcal{L}_{t-1}} + \underbrace{-\log p_\theta(x_0|x_1)}_{\mathcal{L}_0}$$

- $\mathcal{L}_T$: forward process의 끝이 $\mathcal{N}(0,I)$에 가까워지도록 (스케줄이 잘 설계되면 상수)
- $\mathcal{L}_{t-1}$: 각 타임스텝에서의 reverse denoising 품질
- $\mathcal{L}_0$: 최종 복원 품질

두 가우시안 사이의 KL divergence는 closed-form으로 계산 가능하다.

### 5.2 Simplified Loss

Ho et al. (DDPM, 2020)은 이를 다음과 같이 단순화했다:

$$\boxed{\mathcal{L}_{simple} = \mathbb{E}_{t \sim \mathcal{U}[1,T],\, x_0,\, \epsilon \sim \mathcal{N}(0,I)}\!\left[\left\|\epsilon - \epsilon_\theta\!\left(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\right)\right\|^2\right]}$$

**해석**:
1. 랜덤 타임스텝 $t$를 샘플링
2. 랜덤 노이즈 $\epsilon$을 샘플링
3. Closed-form으로 $x_t$를 생성: $x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1-\bar\alpha_t} \epsilon$
4. 신경망의 노이즈 예측 $\epsilon_\theta(x_t, t)$와 실제 노이즈 $\epsilon$ 사이의 MSE 최소화

### 5.3 PyTorch 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionTrainer:
    """DDPM training loss computation."""

    def __init__(self, T: int = 1000, schedule: str = "cosine", device="cpu"):
        self.T = T
        self.device = device
        
        if schedule == "linear":
            self.betas, self.alphas, self.alpha_bars = get_linear_schedule(T)
        elif schedule == "cosine":
            self.betas, self.alphas, self.alpha_bars = get_cosine_schedule(T)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        # GPU로 이동
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)

    def compute_loss(self, model: nn.Module, x0: torch.Tensor) -> torch.Tensor:
        """
        Compute the simplified DDPM training loss.
        
        L_simple = E[ || eps - eps_theta(sqrt(ab_t)*x0 + sqrt(1-ab_t)*eps, t) ||^2 ]
        
        Args:
            model: Noise prediction network, (x_t, t) -> eps_pred, same shape as x_t
            x0:   Clean data, shape (B, ...)
        
        Returns:
            scalar loss
        """
        B = x0.shape[0]
        
        # 1. 랜덤 타임스텝 샘플링
        t = torch.randint(0, self.T, (B,), device=self.device, dtype=torch.long)
        
        # 2. 랜덤 노이즈 샘플링
        eps = torch.randn_like(x0)
        
        # 3. Closed-form forward process: x_t 생성
        ab_t = self.alpha_bars[t]
        
        # x0가 4D (B,C,H,W)인지 2D (B,D)인지에 따라 shape 조정
        # view(-1, *([1]*(x0.dim()-1))) 로 범용적으로 처리
        view_shape = (-1,) + (1,) * (x0.dim() - 1)
        ab_t = ab_t.view(view_shape)
        
        x_t = ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps
        
        # 4. 노이즈 예측
        eps_pred = model(x_t, t)
        
        # 5. MSE loss
        loss = F.mse_loss(eps_pred, eps)
        return loss

    def p_losses(self, model: nn.Module, x0: torch.Tensor,
                 loss_type: str = "l2") -> torch.Tensor:
        """
        Alternative implementation supporting l1/l2/huber loss.
        """
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=self.device)
        eps = torch.randn_like(x0)
        
        view_shape = (-1,) + (1,) * (x0.dim() - 1)
        ab_t = self.alpha_bars[t].view(view_shape)
        x_t = ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * eps
        
        eps_pred = model(x_t, t)
        
        if loss_type == "l1":
            loss = F.l1_loss(eps_pred, eps)
        elif loss_type == "l2":
            loss = F.mse_loss(eps_pred, eps)
        elif loss_type == "huber":
            loss = F.smooth_l1_loss(eps_pred, eps)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
        
        return loss


# --- 테스트 ---
# 간단한 더미 모델로 loss 계산 확인
class DummyModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Linear(dim, dim)
    
    def forward(self, x, t):
        return self.net(x)

device = "cpu"
trainer = DiffusionTrainer(T=1000, schedule="cosine", device=device)
dummy_model = DummyModel(dim=16).to(device)
x0 = torch.randn(4, 16)  # (B, D) for 1D case

loss = trainer.compute_loss(dummy_model, x0)
print(f"Training loss: {loss.item():.4f}")
```

---

## 6. Score Matching 관점

### 6.1 Score Function

Score function은 로그 확률의 그래디언트다:

$$s_\theta(x_t, t) \approx \nabla_{x_t} \log p(x_t)$$

직관: **score는 확률 밀도가 높아지는 방향을 가리킨다**. 노이즈가 낀 이미지에서 score를 따라가면 (gradient ascent) 점점 더 "실제 같은" 이미지를 향해 움직인다.

### 6.2 Noise Prediction과의 관계

놀랍게도, 노이즈 예측과 score matching은 본질적으로 같은 것이다!

$$\epsilon_\theta(x_t, t) \approx -\sqrt{1-\bar\alpha_t} \cdot \nabla_{x_t} \log p(x_t)$$

즉:

$$s_\theta(x_t, t) = -\frac{\epsilon_\theta(x_t, t)}{\sqrt{1-\bar\alpha_t}}$$

**유도**:  
$x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1-\bar\alpha_t} \epsilon$ 이므로,  
$\nabla_{x_t} \log q(x_t | x_0) = -\frac{x_t - \sqrt{\bar\alpha_t} x_0}{1-\bar\alpha_t} = -\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}$

따라서 노이즈를 예측하는 것은 score를 예측하는 것과 동치다.

### 6.3 직관

```
높은 밀도 영역 (실제 이미지)
         ↑
         |  score = ∇ log p(x)
         |         (이 방향을 가리킴)
         |
낮은 밀도 영역 (노이즈)
```

- 노이즈가 많이 낀 $x_t$는 실제 데이터 분포에서 멀리 있다.
- Score는 실제 데이터 분포의 방향을 가리킨다.
- Reverse process는 이 score 방향을 따라 이동하는 것이다.

```python
import torch


def eps_to_score(eps_pred: torch.Tensor, t: torch.Tensor,
                 alpha_bars: torch.Tensor) -> torch.Tensor:
    """
    Convert noise prediction to score function.
    score = -eps / sqrt(1 - alpha_bar_t)
    
    Args:
        eps_pred:   Predicted noise, shape (B, ...)
        t:          Timestep indices, shape (B,)
        alpha_bars: Cumulative product of alphas, shape (T,)
    
    Returns:
        score: Estimated score function, same shape as eps_pred
    """
    view_shape = (-1,) + (1,) * (eps_pred.dim() - 1)
    ab_t = alpha_bars[t].view(view_shape)
    return -eps_pred / (1 - ab_t).sqrt()


def score_to_eps(score: torch.Tensor, t: torch.Tensor,
                 alpha_bars: torch.Tensor) -> torch.Tensor:
    """
    Convert score function to noise prediction.
    eps = -score * sqrt(1 - alpha_bar_t)
    """
    view_shape = (-1,) + (1,) * (score.dim() - 1)
    ab_t = alpha_bars[t].view(view_shape)
    return -score * (1 - ab_t).sqrt()


# 실제 score를 이용한 Langevin dynamics (이론적 예시)
def annealed_langevin_step(x: torch.Tensor, score: torch.Tensor,
                           step_size: float, add_noise: bool = True) -> torch.Tensor:
    """
    One step of Langevin MCMC using estimated score.
    x_{t+1} = x_t + (step_size/2) * score(x_t) + sqrt(step_size) * z, z ~ N(0,I)
    """
    x = x + (step_size / 2) * score
    if add_noise:
        x = x + (step_size ** 0.5) * torch.randn_like(x)
    return x
```

---

## 7. 완전한 Toy DDPM 구현

이제 모든 수학을 1D 가우시안 데이터로 검증한다.  
목표: 1D 가우시안 혼합에서 샘플링하는 작은 DDPM을 처음부터 구현한다.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import math


# =====================================================================
# 1. 노이즈 스케줄
# =====================================================================

def make_cosine_schedule(T: int, s: float = 0.008):
    """Cosine noise schedule, returns (betas, alphas, alpha_bars) each shape (T,)."""
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bars = (f / f[0])[1:].float()
    alpha_bars_prev = torch.cat([torch.tensor([1.0]), alpha_bars[:-1]])
    betas = (1 - alpha_bars / alpha_bars_prev).clamp(0, 0.999)
    alphas = 1 - betas
    return betas, alphas, alpha_bars


# =====================================================================
# 2. Forward Process
# =====================================================================

def q_sample(x0: torch.Tensor, t: torch.Tensor, alpha_bars: torch.Tensor,
             noise: torch.Tensor = None):
    """
    Forward process: sample x_t given x_0 and t.
    x_t = sqrt(ab_t) * x_0 + sqrt(1 - ab_t) * eps
    """
    if noise is None:
        noise = torch.randn_like(x0)
    
    view_shape = (-1,) + (1,) * (x0.dim() - 1)
    ab_t = alpha_bars[t].view(view_shape)
    
    x_t = ab_t.sqrt() * x0 + (1 - ab_t).sqrt() * noise
    return x_t, noise


# =====================================================================
# 3. Noise Predictor (작은 MLP)
# =====================================================================

class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding for timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: shape (B,), integer timesteps
        Returns:
            embedding: shape (B, dim)
        """
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=device) / (half - 1)
        )
        # t shape: (B,), freqs shape: (half,)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)  # (B, half)
        embedding = torch.cat([args.sin(), args.cos()], dim=-1)  # (B, dim)
        return embedding


class ToyNoisePredictorMLP(nn.Module):
    """
    Small MLP for 1D toy diffusion.
    Input:  x_t (B, 1), t (B,)
    Output: predicted noise (B, 1)
    """

    def __init__(self, data_dim: int = 1, time_emb_dim: int = 32,
                 hidden_dim: int = 128):
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)
        
        self.net = nn.Sequential(
            nn.Linear(data_dim + time_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, data_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, data_dim)
            t: (B,) integer timesteps
        Returns:
            eps_pred: (B, data_dim)
        """
        t_emb = self.time_emb(t)          # (B, time_emb_dim)
        h = torch.cat([x, t_emb], dim=-1) # (B, data_dim + time_emb_dim)
        return self.net(h)                 # (B, data_dim)


# =====================================================================
# 4. 학습 루프
# =====================================================================

def train_toy_ddpm(
    n_epochs: int = 2000,
    batch_size: int = 1024,
    T: int = 200,
    lr: float = 3e-4,
    device: str = "cpu",
):
    """
    Train a tiny 1D DDPM on a Gaussian mixture.
    
    Target distribution: 0.5 * N(-2, 0.3) + 0.5 * N(2, 0.3)
    """
    # --- 타겟 데이터 분포 정의 ---
    def sample_data(n: int) -> torch.Tensor:
        """Gaussian mixture: 50% N(-2, 0.3), 50% N(2, 0.3)"""
        which = torch.bernoulli(torch.full((n,), 0.5)).bool()
        x = torch.where(which, torch.randn(n) * 0.3 - 2.0,
                                torch.randn(n) * 0.3 + 2.0)
        return x.unsqueeze(-1)  # (N, 1)

    # --- 스케줄 ---
    betas, alphas, alpha_bars = make_cosine_schedule(T)
    betas = betas.to(device)
    alphas = alphas.to(device)
    alpha_bars = alpha_bars.to(device)

    # --- 모델 & 옵티마이저 ---
    model = ToyNoisePredictorMLP(data_dim=1, time_emb_dim=32, hidden_dim=128)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)

    losses = []
    for epoch in range(n_epochs):
        # 데이터 샘플링
        x0 = sample_data(batch_size).to(device)   # (B, 1)
        
        # 랜덤 타임스텝
        t = torch.randint(0, T, (batch_size,), device=device)
        
        # Forward process: x_t 생성
        x_t, eps = q_sample(x0, t, alpha_bars)
        
        # Noise 예측
        eps_pred = model(x_t, t)
        
        # Loss 계산
        loss = F.mse_loss(eps_pred, eps)
        
        # 역전파
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 200 == 0:
            print(f"  Epoch [{epoch+1:4d}/{n_epochs}] | Loss: {loss.item():.6f}")

    print("Training complete!")
    return model, betas, alphas, alpha_bars, losses


# =====================================================================
# 5. 샘플링 루프
# =====================================================================

@torch.no_grad()
def ddpm_sample_1d(model, n_samples: int, T: int,
                   betas, alphas, alpha_bars, device="cpu"):
    """
    DDPM sampling for 1D data.
    x_T ~ N(0,1) → x_0
    """
    model.eval()
    
    # 순수 가우시안 노이즈에서 시작
    x = torch.randn(n_samples, 1, device=device)
    
    trajectory = [x.cpu().numpy().flatten()]
    
    for t in reversed(range(T)):
        t_batch = torch.full((n_samples,), t, dtype=torch.long, device=device)
        
        # 노이즈 예측
        eps_pred = model(x, t_batch)
        
        # Reverse step: x_{t-1} 계산
        beta_t = betas[t]
        alpha_t = alphas[t]
        alpha_bar_t = alpha_bars[t]
        
        # Posterior mean
        coef = beta_t / (1 - alpha_bar_t).sqrt()
        mean = (1.0 / alpha_t.sqrt()) * (x - coef * eps_pred)
        
        if t > 0:
            # Posterior variance (beta_tilde)
            alpha_bar_prev = alpha_bars[t - 1]
            beta_tilde = beta_t * (1 - alpha_bar_prev) / (1 - alpha_bar_t)
            noise = torch.randn_like(x)
            x = mean + beta_tilde.sqrt() * noise
        else:
            x = mean
        
        if t % 40 == 0:
            trajectory.append(x.cpu().numpy().flatten())
    
    return x.cpu().numpy().flatten(), trajectory


# =====================================================================
# 6. 전체 실행
# =====================================================================

def run_toy_ddpm():
    device = "cpu"  # CPU로 충분한 toy example
    T = 200

    print("=" * 50)
    print("Toy 1D DDPM 학습 시작")
    print("=" * 50)
    print(f"Target: Gaussian mixture (N(-2,0.3) + N(2,0.3))")
    print(f"T={T}, Cosine schedule\n")

    # 학습
    model, betas, alphas, alpha_bars, losses = train_toy_ddpm(
        n_epochs=2000, batch_size=1024, T=T, device=device
    )

    # 샘플링
    print("\n샘플링 중...")
    samples, trajectory = ddpm_sample_1d(
        model, n_samples=2000, T=T,
        betas=betas, alphas=alphas, alpha_bars=alpha_bars, device=device
    )

    # --- 시각화 ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. 학습 곡선
    axes[0].semilogy(losses)
    axes[0].set_title("Training Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)

    # 2. 타겟 vs 생성 샘플 비교
    # 타겟 분포에서 샘플링
    def sample_target(n):
        which = np.random.rand(n) < 0.5
        return np.where(which, np.random.randn(n) * 0.3 - 2.0,
                                np.random.randn(n) * 0.3 + 2.0)

    target_samples = sample_target(2000)
    axes[1].hist(target_samples, bins=60, alpha=0.5, label="Target (Ground Truth)",
                 color="blue", density=True)
    axes[1].hist(samples, bins=60, alpha=0.5, label="DDPM Samples",
                 color="red", density=True)
    axes[1].set_title("Target vs Generated Distribution")
    axes[1].set_xlabel("x")
    axes[1].legend()
    axes[1].grid(True)

    # 3. Reverse process trajectory
    ts_to_show = range(0, len(trajectory), max(1, len(trajectory) // 6))
    cmap = plt.cm.Blues
    for i, idx in enumerate(ts_to_show):
        color = cmap(0.3 + 0.7 * i / max(1, len(list(ts_to_show)) - 1))
        axes[2].hist(trajectory[idx], bins=50, alpha=0.4, density=True,
                     color=color, label=f"step {idx}")
    axes[2].set_title("Reverse Process Trajectory")
    axes[2].set_xlabel("x")
    axes[2].legend(fontsize=7)
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("toy_ddpm.png", dpi=100, bbox_inches="tight")
    plt.show()
    print("\nSaved: toy_ddpm.png")

    # 통계 검증
    print("\n=== 결과 검증 ===")
    print(f"Target distribution: bimodal at -2.0 and +2.0")
    print(f"Generated samples mean: {samples.mean():.3f}  (expected ≈ 0.0)")
    print(f"Generated samples std:  {samples.std():.3f}  (expected ≈ 2.02)")
    
    # 두 모드가 잘 학습되었는지 확인
    left_mode = samples[samples < 0]
    right_mode = samples[samples > 0]
    print(f"Left mode center:  {left_mode.mean():.3f}  (expected ≈ -2.0)")
    print(f"Right mode center: {right_mode.mean():.3f}  (expected ≈ +2.0)")
    print(f"Mode balance: {len(left_mode)/len(samples):.2f} / "
          f"{len(right_mode)/len(samples):.2f} (expected ≈ 0.50/0.50)")

    return model, samples


# 실행
if __name__ == "__main__":
    model, samples = run_toy_ddpm()
```

---

## 핵심 요약

| 개념 | 수식 | 직관 |
|------|------|------|
| Forward (1 step) | $x_t = \sqrt{1-\beta_t} x_{t-1} + \sqrt{\beta_t}\epsilon$ | 조금씩 노이즈 추가 |
| Forward (closed-form) | $x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1-\bar\alpha_t}\epsilon$ | 원본에서 직접 계산 |
| Reverse step | $x_{t-1} = \frac{1}{\sqrt{\alpha_t}}(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta) + \sigma_t z$ | 노이즈 추정 후 제거 |
| Training loss | $\|\epsilon - \epsilon_\theta(x_t, t)\|^2$ | 실제 노이즈와 예측 노이즈 MSE |
| Score function | $s_\theta = -\epsilon_\theta / \sqrt{1-\bar\alpha_t}$ | 데이터 분포 방향 |

다음 튜토리얼: [03_vae.md](03_vae.md) — Stable Diffusion의 VAE 구현
