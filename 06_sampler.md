# 06. DDPM & DDIM 샘플러 구현

## 학습 목표

- DDPM 역방향 샘플링 공식을 이해하고 구현한다
- DDIM의 핵심 아이디어(non-Markovian, deterministic)를 유도한다
- Timestep 서브샘플링으로 스텝 수를 1000 → 50으로 줄이는 원리를 이해한다
- DPM-Solver++의 이론적 배경을 파악한다

---

## 1. Sampler의 역할

학습이 끝난 U-Net $\epsilon_\theta$는 노이즈 $x_t$와 타임스텝 $t$가 주어졌을 때 **추가된 노이즈를 예측**한다. 샘플러(sampler)의 역할은 그 예측값 $\epsilon_\theta(x_t, t)$를 이용해 **$x_t$에서 $x_{t-1}$을 계산**하는 것이다.

수식으로 표현하면:

$$x_{t-1} = \text{Sampler.step}(\epsilon_\theta, x_t, t)$$

### 왜 다양한 샘플러가 존재하는가?

Forward process(학습 과정)는 다음과 같이 정의된다:

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{\alpha_t} x_{t-1}, (1 - \alpha_t) I)$$

누적 곱 $\bar\alpha_t = \prod_{s=1}^{t} \alpha_s$를 사용하면 임의의 timestep에서 직접 샘플링할 수 있다:

$$q(x_t | x_0) = \mathcal{N}(x_t; \sqrt{\bar\alpha_t} x_0, (1 - \bar\alpha_t) I)$$

이 forward process의 **역방향(reverse process)**은 SDE(확률 미분 방정식) 또는 ODE(상미분 방정식)로 표현된다. 서로 다른 샘플러는 이 역방향 SDE/ODE를 **근사하는 방식**이 다르다:

- **DDPM**: 역방향 SDE를 Markovian 방식으로 근사 (확률적)
- **DDIM**: 역방향 ODE를 non-Markovian 방식으로 근사 (결정론적 옵션 있음)
- **DPM-Solver++**: ODE를 고차(higher-order) 수치 적분으로 근사

---

## 2. DDPM 샘플러 구현

### 2.1 역방향 스텝 공식

DDPM의 reverse step은 다음 posterior를 계산한다:

$$q(x_{t-1} | x_t, x_0) = \mathcal{N}(x_{t-1}; \tilde\mu_t(x_t, x_0), \tilde\beta_t I)$$

여기서:
- $\tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t} \cdot (1 - \alpha_t)$

$x_0$를 직접 알 수 없으므로 U-Net의 예측 $\epsilon_\theta$로 $x_0$를 추정한다:

$$\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t} \, \epsilon_\theta}{\sqrt{\bar\alpha_t}}$$

이를 대입하면 평균 $\mu_\theta$:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar\alpha_t}} \epsilon_\theta \right)$$

최종 reverse step:

$$\boxed{x_{t-1} = \mu_\theta(x_t, t) + \sqrt{\tilde\beta_t} \, z, \quad z \sim \mathcal{N}(0, I)}$$

$t = 1$일 때는 노이즈를 추가하지 않는다 ($z = 0$).

### 2.2 PyTorch 구현

```python
import torch
import numpy as np
from typing import Optional, Tuple


class DDPMSampler:
    """
    DDPM (Denoising Diffusion Probabilistic Models) 샘플러.
    Ho et al. (2020) 논문 구현.
    
    학습 시: 1000 스텝 사용
    추론 시: 동일하게 1000 스텝 사용 (느림)
    """

    def __init__(self, num_train_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012):
        self.num_train_timesteps = num_train_timesteps

        # Linear beta schedule
        # SD 1.x는 scaled_linear schedule 사용: beta = linspace(sqrt(start), sqrt(end))^2
        self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=torch.float32) ** 2

        self.alphas = 1.0 - self.betas                          # alpha_t
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0) # ᾱ_t

        # ᾱ_{t-1}: t=0일 때는 1.0으로 패딩
        self.alphas_cumprod_prev = torch.cat([
            torch.tensor([1.0]),
            self.alphas_cumprod[:-1]
        ])

        # 역방향 posterior 분산: β̃_t
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

        # 수치 안정성을 위해 log 클리핑
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )

        # μ_θ 계산에 필요한 계수들
        # coeff1 = 1 / sqrt(alpha_t)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # coeff2 = (1 - alpha_t) / sqrt(1 - ᾱ_t)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # x_t 생성에 필요: sqrt(ᾱ_t)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)

        # 추론 시 사용할 timestep 목록 (기본값: 역순 전체)
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1)
        self.num_inference_steps = num_train_timesteps

    def set_inference_timesteps(self, num_inference_steps: int):
        """
        추론 시 사용할 timestep 수를 설정한다.
        DDPM은 전체 1000 스텝을 써야 하므로, 여기서는 단순히 기록만 한다.
        (실제로 서브샘플링하면 DDPM이 아닌 DDIM처럼 동작해야 함)
        """
        self.num_inference_steps = num_inference_steps
        # DDPM은 등간격으로 스텝을 건너뜀 (추천하지 않음 - DDIM 사용 권장)
        step_ratio = self.num_train_timesteps // num_inference_steps
        self.timesteps = torch.arange(0, num_inference_steps) * step_ratio
        self.timesteps = torch.flip(self.timesteps, dims=[0])

    def _get_prev_timestep(self, t: int) -> int:
        """이전 timestep 반환."""
        return t - self.num_train_timesteps // self.num_inference_steps

    def step(
        self,
        noise_pred: torch.Tensor,    # U-Net이 예측한 ε_θ, shape: (B, C, H, W)
        timestep: int,               # 현재 timestep t
        latent: torch.Tensor,        # 현재 잠재 변수 x_t, shape: (B, C, H, W)
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        DDPM reverse step: x_t → x_{t-1}
        
        반환값: x_{t-1}
        """
        t = timestep
        device = latent.device

        # 스칼라 계수 추출 (shape: scalar)
        alpha_t          = self.alphas[t].to(device)
        alpha_cumprod_t  = self.alphas_cumprod[t].to(device)
        alpha_cumprod_prev = self.alphas_cumprod_prev[t].to(device)
        beta_t           = self.betas[t].to(device)
        sqrt_one_minus_ac = self.sqrt_one_minus_alphas_cumprod[t].to(device)

        # ── Step 1: μ_θ 계산 ──────────────────────────────────────────
        # μ_θ = (1/√α_t) * (x_t - (1-α_t)/√(1-ᾱ_t) * ε_θ)
        coeff = (1.0 - alpha_t) / sqrt_one_minus_ac
        pred_mean = self.sqrt_recip_alphas[t].to(device) * (latent - coeff * noise_pred)

        # ── Step 2: 노이즈 추가 (t > 0일 때만) ───────────────────────
        # β̃_t = (1 - ᾱ_{t-1}) / (1 - ᾱ_t) * β_t
        posterior_var = (
            (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod_t) * beta_t
        )
        posterior_std = torch.sqrt(posterior_var.clamp(min=1e-20))

        if t > 0:
            z = torch.randn(latent.shape, generator=generator, device=device, dtype=latent.dtype)
            x_prev = pred_mean + posterior_std * z
        else:
            # t=0: 마지막 스텝에서는 노이즈 없음
            x_prev = pred_mean

        return x_prev

    @torch.no_grad()
    def add_noise(
        self,
        original: torch.Tensor,  # x_0
        noise: torch.Tensor,     # ε ~ N(0, I)
        timestep: torch.Tensor,  # t
    ) -> torch.Tensor:
        """
        Forward process: x_0 → x_t
        x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε
        img2img에서 사용.
        """
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[timestep].to(original.device)
        sqrt_one_minus  = self.sqrt_one_minus_alphas_cumprod[timestep].to(original.device)

        # 브로드캐스트를 위해 shape 맞춤
        while sqrt_alpha_prod.dim() < original.dim():
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus  = sqrt_one_minus.unsqueeze(-1)

        return sqrt_alpha_prod * original + sqrt_one_minus * noise


# ── 사용 예시 ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    sampler = DDPMSampler(num_train_timesteps=1000)
    sampler.set_inference_timesteps(1000)  # DDPM은 1000 스텝 필요

    # 가상의 U-Net 예측과 현재 latent
    noise_pred = torch.randn(1, 4, 64, 64)
    latent     = torch.randn(1, 4, 64, 64)

    # 역방향으로 순차 denoising
    for t in sampler.timesteps:
        latent = sampler.step(noise_pred, t.item(), latent)

    print(f"최종 latent shape: {latent.shape}")
    print("DDPM은 1000 스텝 필요 → 매우 느림 (약 수 분)")
```

### 2.3 왜 T=1000 스텝이 느린가?

DDPM의 추론은 **T번의 U-Net forward pass**를 요구한다:

| 설정 | U-Net 호출 수 | RTX 3090 기준 소요 시간 |
|------|--------------|----------------------|
| T=1000 | 1000회 | ~60초 |
| DDIM T=50 | 50회 | ~3초 |
| DPM-Solver++ T=20 | 20회 | ~1.2초 |

U-Net은 전체 파이프라인에서 가장 무거운 모듈이므로, 호출 횟수를 줄이는 것이 핵심이다.

---

## 3. DDIM 샘플러 유도

### 3.1 핵심 아이디어: Non-Markovian Process

DDPM의 forward process는 **Markovian**이다:

$$q_{\text{DDPM}}(x_{1:T} | x_0) = \prod_{t=1}^{T} q(x_t | x_{t-1})$$

Song et al. (2020)은 **동일한 marginal distribution $q(x_t|x_0)$을 유지**하면서도 non-Markovian인 forward process를 정의할 수 있음을 보였다:

$$q_\sigma(x_{t-1} | x_t, x_0) = \mathcal{N}\!\left(
    \sqrt{\bar\alpha_{t-1}} x_0 + \sqrt{1 - \bar\alpha_{t-1} - \sigma_t^2} \cdot \frac{x_t - \sqrt{\bar\alpha_t} x_0}{\sqrt{1-\bar\alpha_t}},
    \; \sigma_t^2 I
\right)$$

여기서 $\sigma_t$는 자유 파라미터다. 중요한 것은 이 분포가 $q(x_t|x_0) = \mathcal{N}(\sqrt{\bar\alpha_t} x_0, (1-\bar\alpha_t)I)$와 **동일한 marginal**을 가진다는 점이다.

### 3.2 DDIM Reverse Step 공식

$x_0$를 U-Net 예측으로 대체하면:

$$\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t} \, \epsilon_\theta}{\sqrt{\bar\alpha_t}}$$

Reverse step:

$$\boxed{
x_{t-1} = \underbrace{\sqrt{\bar\alpha_{t-1}} \, \hat{x}_0}_{\text{predicted }x_0 \text{ 방향}}
         + \underbrace{\sqrt{1 - \bar\alpha_{t-1} - \sigma_t^2} \, \epsilon_\theta}_{\text{노이즈 방향 이동}}
         + \underbrace{\sigma_t \, \epsilon}_{\text{확률적 노이즈}}
}$$

### 3.3 $\sigma_t$에 따른 동작 차이

**$\sigma_t = 0$ (완전 결정론적)**:
$$x_{t-1} = \sqrt{\bar\alpha_{t-1}} \, \hat{x}_0 + \sqrt{1 - \bar\alpha_{t-1}} \, \epsilon_\theta$$
- 같은 시드 → 항상 같은 이미지
- Timestep을 건너뛰어도 (subsampling) 품질이 잘 유지됨

**$\sigma_t = \sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\left(1 - \frac{\bar\alpha_t}{\bar\alpha_{t-1}}\right)}$ (DDPM과 동치)**:
- 수식을 정리하면 DDPM의 $\tilde\beta_t$와 동일
- DDIM이 DDPM을 특수 케이스로 포함한다는 의미

**$\sigma_t = \eta \cdot \sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\left(1 - \frac{\bar\alpha_t}{\bar\alpha_{t-1}}\right)}$**:
- $\eta=0$: 완전 결정론적 (DDIM)
- $\eta=1$: DDPM과 동일

### 3.4 PyTorch 구현

```python
class DDIMSampler:
    """
    DDIM (Denoising Diffusion Implicit Models) 샘플러.
    Song et al. (2020) 논문 구현.
    
    핵심 장점:
    - 50 스텝만으로도 고품질 이미지 생성
    - eta=0이면 결정론적 (같은 시드 = 같은 이미지)
    """

    def __init__(self, num_train_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012):
        self.num_train_timesteps = num_train_timesteps

        # Scaled linear schedule (SD 1.x 표준)
        self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps, dtype=torch.float32) ** 2
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # 추론용 파라미터 (set_inference_timesteps에서 설정)
        self.timesteps: torch.Tensor = None
        self.num_inference_steps: int = None
        self.eta: float = 0.0

    def set_inference_timesteps(self, num_inference_steps: int, eta: float = 0.0):
        """
        추론 timestep 서브셋을 설정한다.
        
        Args:
            num_inference_steps: 사용할 스텝 수 (예: 50)
            eta: 확률성 조절 (0.0=결정론적, 1.0=DDPM과 동치)
        """
        self.num_inference_steps = num_inference_steps
        self.eta = eta

        # 1000 스텝을 num_inference_steps개로 균등 서브샘플링
        # 예: num_inference_steps=50이면 1000/50=20 간격으로
        # [999, 979, 959, ..., 19] 형태
        step_ratio = self.num_train_timesteps // num_inference_steps
        timesteps = (torch.arange(0, num_inference_steps) * step_ratio).long()
        self.timesteps = torch.flip(timesteps, dims=[0])  # 역순 (T→0)

    def _get_prev_timestep(self, t: int) -> int:
        """현재 t에 대응하는 t-1 (서브샘플링된 스텝 기준)."""
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        return t - step_ratio

    def step(
        self,
        noise_pred: torch.Tensor,   # ε_θ(x_t, t), shape: (B, C, H, W)
        timestep: int,              # 현재 t
        latent: torch.Tensor,       # x_t
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        DDIM reverse step: x_t → x_{t-1}
        
        반환값: x_{t-1}
        """
        t     = timestep
        t_prev = self._get_prev_timestep(t)
        device = latent.device

        # ᾱ_t, ᾱ_{t-1} 추출
        alpha_cumprod_t = self.alphas_cumprod[t].to(device)
        alpha_cumprod_prev = (
            self.alphas_cumprod[t_prev].to(device)
            if t_prev >= 0
            else torch.tensor(1.0, device=device)
        )

        # ── Step 1: x_0 예측 ─────────────────────────────────────────
        # x̂_0 = (x_t - sqrt(1 - ᾱ_t) * ε_θ) / sqrt(ᾱ_t)
        sqrt_alpha_prod_t       = alpha_cumprod_t.sqrt()
        sqrt_one_minus_alpha_t  = (1.0 - alpha_cumprod_t).sqrt()

        pred_x0 = (latent - sqrt_one_minus_alpha_t * noise_pred) / sqrt_alpha_prod_t

        # 수치 안정성을 위한 클리핑 (선택적)
        # pred_x0 = pred_x0.clamp(-1, 1)

        # ── Step 2: σ_t 계산 ─────────────────────────────────────────
        # σ_t = η * sqrt((1-ᾱ_{t-1})/(1-ᾱ_t)) * sqrt(1 - ᾱ_t/ᾱ_{t-1})
        if self.eta > 0 and t_prev >= 0:
            sigma_t = (
                self.eta
                * torch.sqrt(
                    (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod_t)
                    * (1.0 - alpha_cumprod_t / alpha_cumprod_prev)
                )
            )
        else:
            sigma_t = torch.tensor(0.0, device=device)

        # ── Step 3: x_{t-1} 계산 ──────────────────────────────────────
        # "노이즈 방향" 벡터 (ε_θ에 해당하는 방향)
        # x_{t-1} = sqrt(ᾱ_{t-1}) * x̂_0
        #         + sqrt(1 - ᾱ_{t-1} - σ_t²) * ε_θ
        #         + σ_t * z
        sqrt_alpha_prev = alpha_cumprod_prev.sqrt()

        # sqrt(1 - ᾱ_{t-1} - σ_t²): 노이즈 방향 계수
        dir_xt_coeff = torch.sqrt(
            torch.clamp(1.0 - alpha_cumprod_prev - sigma_t ** 2, min=0.0)
        )

        x_prev = sqrt_alpha_prev * pred_x0 + dir_xt_coeff * noise_pred

        if self.eta > 0 and t > 0:
            z = torch.randn(latent.shape, generator=generator, device=device, dtype=latent.dtype)
            x_prev = x_prev + sigma_t * z

        return x_prev
```

---

## 4. Timestep 서브샘플링

### 4.1 원리

DDIM의 핵심 혁신은 **임의의 timestep 부분집합**을 사용해도 품질이 유지된다는 것이다.

DDPM에서 $x_{t-1}$을 계산하려면 반드시 $x_{t}$가 필요하다 (Markovian). 그러나 DDIM은 **$x_0$에 대한 예측**을 매 스텝마다 다시 계산하므로, 스텝을 건너뛰어도 일관성이 유지된다.

### 4.2 서브샘플링 방법

```python
def create_timestep_subset(num_train_steps: int = 1000, num_inference_steps: int = 50) -> torch.Tensor:
    """
    1000개 timestep에서 50개를 균등 간격으로 선택.
    
    예시 (50 스텝 선택):
    step_ratio = 1000 // 50 = 20
    선택된 timestep: [0, 20, 40, ..., 980] → 역순 → [980, 960, ..., 20, 0]
    """
    step_ratio = num_train_steps // num_inference_steps
    # 0-indexed로 선택 후 역순 정렬
    timesteps = torch.arange(0, num_inference_steps) * step_ratio
    return torch.flip(timesteps, dims=[0])

# 실제 선택된 timestep 확인
ts = create_timestep_subset(1000, 50)
print(f"선택된 timestep (처음 5개): {ts[:5].tolist()}")
# → [980, 960, 940, 920, 900]
print(f"선택된 timestep (마지막 5개): {ts[-5:].tolist()}")
# → [40, 20, 0, -20, ...]  ← 실제는 0에서 종료
```

### 4.3 왜 품질이 유지되는가?

수학적 직관: DDIM의 reverse step은 다음을 반복한다:

1. 현재 $x_t$에서 $\hat{x}_0$를 추정
2. $\hat{x}_0$와 $\epsilon_\theta$ 방향을 선형 결합해 $x_{t-1}$ 계산

건너뛴 timestep에서의 $\hat{x}_0$ 추정이 충분히 정확하다면, 중간 스텝을 생략해도 큰 오차가 없다. U-Net이 강력한 denoiser이기 때문에 20~50 스텝에서도 좋은 결과를 낸다.

---

## 5. 두 Sampler 비교 구현

```python
import torch
import torch.nn as nn
from typing import Optional, List
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# ───────────────────────────────────────────────────────────────────────
# 공통 유틸리티
# ───────────────────────────────────────────────────────────────────────

def make_beta_schedule(num_train_timesteps: int = 1000,
                        beta_start: float = 0.00085,
                        beta_end: float   = 0.012) -> torch.Tensor:
    """Scaled linear beta schedule (SD 1.x)."""
    return torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2


# ───────────────────────────────────────────────────────────────────────
# DDPM 샘플러 (완성 버전)
# ───────────────────────────────────────────────────────────────────────

class DDPMSampler:
    def __init__(self, num_train_timesteps: int = 1000):
        self.num_train_timesteps = num_train_timesteps
        self.betas               = make_beta_schedule(num_train_timesteps)
        self.alphas              = 1.0 - self.betas
        self.alphas_cumprod      = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        self.sqrt_recip_alphas   = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance  = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

        # 추론용 (기본: 전체 1000 스텝)
        self.num_inference_steps = num_train_timesteps
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1)

    def set_inference_timesteps(self, num_inference_steps: int):
        self.num_inference_steps = num_inference_steps
        step_ratio     = self.num_train_timesteps // num_inference_steps
        timesteps      = (torch.arange(0, num_inference_steps) * step_ratio).long()
        self.timesteps = torch.flip(timesteps, dims=[0])

    def step(
        self,
        noise_pred: torch.Tensor,
        timestep: int,
        latent: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        t      = timestep
        device = latent.device

        alpha_t       = self.alphas[t].to(device)
        beta_t        = self.betas[t].to(device)
        alpha_cp_t    = self.alphas_cumprod[t].to(device)
        alpha_cp_prev = self.alphas_cumprod_prev[t].to(device)
        sqrt_one_m    = self.sqrt_one_minus_alphas_cumprod[t].to(device)

        # μ_θ 계산
        coeff     = (1.0 - alpha_t) / sqrt_one_m
        pred_mean = self.sqrt_recip_alphas[t].to(device) * (latent - coeff * noise_pred)

        # β̃_t 계산
        posterior_var = (1.0 - alpha_cp_prev) / (1.0 - alpha_cp_t) * beta_t
        posterior_std = torch.sqrt(posterior_var.clamp(min=1e-20))

        if t > 0:
            z      = torch.randn(latent.shape, generator=generator, device=device, dtype=latent.dtype)
            x_prev = pred_mean + posterior_std * z
        else:
            x_prev = pred_mean

        return x_prev

    def add_noise(
        self,
        original: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """x_0 → x_t (img2img 용)."""
        device = original.device
        sqrt_ap  = self.sqrt_alphas_cumprod[timestep].to(device)
        sqrt_omp = self.sqrt_one_minus_alphas_cumprod[timestep].to(device)
        while sqrt_ap.dim() < original.dim():
            sqrt_ap  = sqrt_ap.unsqueeze(-1)
            sqrt_omp = sqrt_omp.unsqueeze(-1)
        return sqrt_ap * original + sqrt_omp * noise


# ───────────────────────────────────────────────────────────────────────
# DDIM 샘플러 (완성 버전)
# ───────────────────────────────────────────────────────────────────────

class DDIMSampler:
    def __init__(self, num_train_timesteps: int = 1000):
        self.num_train_timesteps = num_train_timesteps
        self.betas          = make_beta_schedule(num_train_timesteps)
        self.alphas         = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.num_inference_steps: int          = None
        self.timesteps: torch.Tensor           = None
        self.eta: float                        = 0.0

    def set_inference_timesteps(self, num_inference_steps: int, eta: float = 0.0):
        self.num_inference_steps = num_inference_steps
        self.eta                 = eta
        step_ratio      = self.num_train_timesteps // num_inference_steps
        timesteps       = (torch.arange(0, num_inference_steps) * step_ratio).long()
        self.timesteps  = torch.flip(timesteps, dims=[0])

    def _get_prev_timestep(self, t: int) -> int:
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        return t - step_ratio

    def step(
        self,
        noise_pred: torch.Tensor,
        timestep: int,
        latent: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        t      = timestep
        t_prev = self._get_prev_timestep(t)
        device = latent.device

        ac_t    = self.alphas_cumprod[t].to(device)
        ac_prev = self.alphas_cumprod[t_prev].to(device) if t_prev >= 0 else torch.tensor(1.0, device=device)

        # x̂_0 예측
        sqrt_ac_t  = ac_t.sqrt()
        sqrt_om_t  = (1.0 - ac_t).sqrt()
        pred_x0    = (latent - sqrt_om_t * noise_pred) / sqrt_ac_t

        # σ_t 계산
        if self.eta > 0 and t_prev >= 0:
            sigma_t = self.eta * torch.sqrt(
                (1.0 - ac_prev) / (1.0 - ac_t) * (1.0 - ac_t / ac_prev)
            )
        else:
            sigma_t = torch.tensor(0.0, device=device)

        # x_{t-1} = sqrt(ᾱ_{t-1}) * x̂_0 + sqrt(1 - ᾱ_{t-1} - σ²) * ε_θ + σ * z
        dir_coeff = torch.sqrt(torch.clamp(1.0 - ac_prev - sigma_t**2, min=0.0))
        x_prev    = ac_prev.sqrt() * pred_x0 + dir_coeff * noise_pred

        if self.eta > 0 and t > 0:
            z      = torch.randn(latent.shape, generator=generator, device=device, dtype=latent.dtype)
            x_prev = x_prev + sigma_t * z

        return x_prev

    def add_noise(
        self,
        original: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        device  = original.device
        sqrt_ap = self.sqrt_alphas_cumprod[timestep].to(device)
        sqrt_om = self.sqrt_one_minus_alphas_cumprod[timestep].to(device)
        while sqrt_ap.dim() < original.dim():
            sqrt_ap = sqrt_ap.unsqueeze(-1)
            sqrt_om = sqrt_om.unsqueeze(-1)
        return sqrt_ap * original + sqrt_om * noise


# ───────────────────────────────────────────────────────────────────────
# 비교 실험
# ───────────────────────────────────────────────────────────────────────

def compare_samplers(unet_fn, num_steps_list: List[int] = [50, 20, 10]):
    """
    DDPM vs DDIM을 여러 스텝 수에서 비교하는 실험.
    unet_fn: (latent, t) → noise_pred 를 반환하는 함수
    """
    results = {}
    torch.manual_seed(42)
    init_latent = torch.randn(1, 4, 64, 64)

    # DDIM, 다양한 스텝 수
    for n_steps in num_steps_list:
        sampler = DDIMSampler()
        sampler.set_inference_timesteps(n_steps, eta=0.0)
        latent = init_latent.clone()
        for t in sampler.timesteps:
            noise_pred = unet_fn(latent, t.item())
            latent     = sampler.step(noise_pred, t.item(), latent)
        results[f"DDIM_{n_steps}steps"] = latent

    # DDIM eta=1.0 (DDPM 동치)
    sampler = DDIMSampler()
    sampler.set_inference_timesteps(50, eta=1.0)
    torch.manual_seed(42)
    latent = init_latent.clone()
    for t in sampler.timesteps:
        noise_pred = unet_fn(latent, t.item())
        latent     = sampler.step(noise_pred, t.item(), latent)
    results["DDIM_eta1.0_50steps"] = latent

    return results
```

### 5.1 DDPM vs DDIM 비교표

| 특성 | DDPM | DDIM |
|------|------|------|
| 필요 스텝 수 | 1000 | 20-50 |
| 결정론성 | 확률적 | $\eta=0$이면 결정론적 |
| 시드 재현성 | 불안정 | $\eta=0$이면 완벽 |
| 이론적 근거 | Markovian SDE | Non-Markovian ODE |
| Timestep 서브샘플링 | 불가 (품질 저하) | 가능 |

---

## 6. DPM-Solver++ 개요 (이론)

### 6.1 역방향 확산 = ODE 풀기

DDIM의 결정론적 경우 ($\eta=0$)는 다음 ODE를 수치 적분하는 것과 동일하다:

$$\frac{dx}{dt} = f(t) x + \frac{g(t)^2}{2\sigma_t} \epsilon_\theta(x, t)$$

DDIM은 이를 **1차 오일러 방법**으로 근사한다. 더 정확한 수치 방법을 쓰면 더 적은 스텝으로 같은 품질을 얻을 수 있다.

### 6.2 DPM-Solver++ 핵심 아이디어

Lu et al. (2022)은 다음을 발견했다:

1. **ODE의 해를 $\epsilon_\theta$에 대한 적분으로 표현**
2. **Taylor 급수 전개로 $\epsilon_\theta$의 고차 미분항 추가**
3. **다단계 방법(multistep)으로 이전 스텝의 $\epsilon_\theta$ 값 재활용**

2차 DPM-Solver++의 update rule (개념적):

$$x_{t-1} \approx \frac{\sqrt{\bar\alpha_{t-1}}}{\sqrt{\bar\alpha_t}} x_t
- \sqrt{\bar\alpha_{t-1}} \left[ e^{h} - 1 \right] \epsilon_\theta(x_t, t)
+ \frac{\sqrt{\bar\alpha_{t-1}}}{2} \left[ e^{h} - 1 \right] \left(\epsilon_\theta(x_t, t) - \epsilon_\theta(x_{t'}, t')\right)$$

여기서 $h = \lambda_{t-1} - \lambda_t$ (노이즈 레벨 공간에서의 간격).

### 6.3 왜 20 스텝으로 충분한가?

| 방법 | 차수 | 20 스텝 품질 |
|------|------|------------|
| DDIM | 1차 | 보통 |
| DPM-Solver++ (2M) | 2차 | 우수 |
| DPM-Solver++ (3M) | 3차 | 최우수 |

2차 방법은 스텝당 오차가 $O(h^3)$인 반면 1차(DDIM)는 $O(h^2)$이므로, 같은 스텝 수에서 오차가 훨씬 작다.

```python
# DPM-Solver++를 직접 구현하는 것은 복잡하므로,
# 실제 프로젝트에서는 diffusers 라이브러리 활용
from diffusers import DPMSolverMultistepScheduler

scheduler = DPMSolverMultistepScheduler(
    num_train_timesteps=1000,
    beta_start=0.00085,
    beta_end=0.012,
    beta_schedule="scaled_linear",
    solver_order=2,              # 2차 방법
    thresholding=False,
    algorithm_type="dpmsolver++",
)
scheduler.set_timesteps(20)     # 20 스텝으로 고품질 생성
print(f"DPM-Solver++ timesteps: {scheduler.timesteps[:5]}")
```

---

## 요약

| 개념 | 핵심 내용 |
|------|----------|
| DDPM Sampler | $\mu_\theta + \tilde\beta_t^{1/2} z$, 1000 스텝 필요, 느림 |
| DDIM Sampler | Non-Markovian ODE, 50 스텝으로 충분, $\eta=0$이면 결정론적 |
| Timestep 서브샘플링 | DDIM만 가능, 균등 간격 선택, 품질 유지 |
| DPM-Solver++ | 고차 ODE solver, 20 스텝으로 DDIM 50 스텝 품질 달성 |

다음 튜토리얼에서는 조건부 생성을 위한 **Classifier-Free Guidance**를 다룬다.
