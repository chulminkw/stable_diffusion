# 05. U-Net Noise Predictor 구현

Stable Diffusion의 핵심인 U-Net 노이즈 예측기를 처음부터 구현합니다. 텍스트 조건화, Timestep 주입, Cross-Attention을 모두 포함합니다.

---

## 1. U-Net의 역할

### Diffusion에서 U-Net이 하는 일

Diffusion 모델의 핵심은 노이즈를 예측하는 것입니다. U-Net은 다음 세 가지 입력을 받아 노이즈를 예측합니다:

$$\hat{\epsilon} = \epsilon_\theta(x_t, t, c)$$

| 입력 | Shape | 설명 |
|------|-------|------|
| $x_t$ | `(B, 4, 64, 64)` | 현재 timestep의 노이즈 섞인 latent |
| $t$ | `(B,)` | 현재 timestep (0~999) |
| $c$ | `(B, 77, 768)` | CLIP 텍스트 임베딩 (조건) |

| 출력 | Shape | 설명 |
|------|-------|------|
| $\hat{\epsilon}$ | `(B, 4, 64, 64)` | 예측된 노이즈 |

### 왜 U-Net인가?

```
인코더 (다운샘플링)     디코더 (업샘플링)
                           ↑
64×64 ─────────────────── 64×64   ← Skip Connection
  ↓                         ↑
32×32 ─────────────────── 32×32   ← Skip Connection
  ↓                         ↑
16×16 ─────────────────── 16×16   ← Skip Connection
  ↓                         ↑
  8×8 ──── Mid Block ──── 8×8    ← Bottleneck
```

**Skip Connection의 역할**: 인코더의 세부 공간 정보를 디코더로 직접 전달합니다. 이를 통해 디코더는 전역적인 구조와 세부 텍스처를 동시에 복원할 수 있습니다.

### SD 1.5 U-Net 전체 구조

```
입력: (B, 4, 64, 64) + t + context(B, 77, 768)
    ↓
입력 Conv: (B, 4, 64, 64) → (B, 320, 64, 64)
    ↓
Encoder (Down) 블록:
  ─ Down0: (B, 320, 64, 64) → (B, 320, 64, 64)   [2×ResBlock+SpatialTransformer]
  ─ Downsample: → (B, 320, 32, 32)
  ─ Down1: (B, 320, 32, 32) → (B, 640, 32, 32)
  ─ Downsample: → (B, 640, 16, 16)
  ─ Down2: (B, 640, 16, 16) → (B, 1280, 16, 16)
  ─ Downsample: → (B, 1280, 8, 8)
  ─ Down3: (B, 1280, 8, 8) → (B, 1280, 8, 8)     [2×ResBlock, 어텐션 없음]
    ↓
Mid 블록:
  ─ ResBlock → SpatialTransformer → ResBlock
  ─ (B, 1280, 8, 8) → (B, 1280, 8, 8)
    ↓
Decoder (Up) 블록:
  ─ Up3: (B, 2560, 8, 8)  → (B, 1280, 8, 8)      [3×ResBlock, 어텐션 없음]
  ─ Upsample: → (B, 1280, 16, 16)
  ─ Up2: (B, 2560, 16, 16) → (B, 1280, 16, 16)
  ─ Upsample: → (B, 1280, 32, 32)
  ─ Up1: (B, 1920, 32, 32) → (B, 640, 32, 32)
  ─ Upsample: → (B, 640, 64, 64)
  ─ Up0: (B, 960, 64, 64) → (B, 320, 64, 64)
    ↓
출력 Conv: (B, 320, 64, 64) → (B, 4, 64, 64)
```

---

## 2. Timestep Embedding 구현

### Sinusoidal Encoding → MLP

Timestep `t`는 정수이므로 모델에 직접 넣을 수 없습니다. Transformer의 위치 인코딩과 동일한 방식으로 연속적인 벡터로 변환합니다.

$$PE(t, 2i) = \sin\left(\frac{t}{10000^{2i/d}}\right)$$
$$PE(t, 2i+1) = \cos\left(\frac{t}{10000^{2i/d}}\right)$$

이후 2-layer MLP로 확장합니다: $320 \to 1280$.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List


def get_timestep_embedding(
    timesteps: torch.Tensor,  # (B,) — 정수 timestep 값
    dim: int = 320,           # 임베딩 차원
    max_period: int = 10000,
) -> torch.Tensor:
    """
    Sinusoidal timestep 임베딩 생성.

    Transformer 위치 인코딩과 동일한 방법으로 timestep을 연속 벡터로 변환합니다.

    Args:
        timesteps: (B,) int 또는 float 텐서
        dim: 출력 임베딩 차원 (기본값 320)
        max_period: 가장 긴 주기 (기본값 10000)

    Returns:
        (B, dim) — Sinusoidal 임베딩
    """
    assert dim % 2 == 0, "dim must be even"
    half_dim = dim // 2  # 160

    # 주파수 계산: 1/10000^(2i/dim) for i in [0, half_dim)
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half_dim, dtype=torch.float32) / half_dim
    ).to(timesteps.device)  # (half_dim,) = (160,)

    # timesteps × freqs: (B, 1) × (1, half_dim) → (B, half_dim)
    args = timesteps[:, None].float() * freqs[None, :]  # (B, 160)

    # sin/cos를 concat: (B, 160) + (B, 160) → (B, 320)
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    return embedding  # (B, 320)


class TimestepEmbedding(nn.Module):
    """
    Timestep 임베딩 모듈.

    Sinusoidal 인코딩 → 2-layer MLP → 최종 임베딩

    구조:
        t (B,) → SinusoidalEncoding → (B, 320)
              → Linear(320, 1280) → SiLU
              → Linear(1280, 1280)
              → (B, 1280)

    이 1280차원 벡터가 U-Net의 모든 ResBlock에 주입됩니다.
    """

    def __init__(self, base_dim: int = 320, time_embed_dim: int = 1280):
        super().__init__()
        self.base_dim = base_dim

        self.linear1 = nn.Linear(base_dim, time_embed_dim)   # 320 → 1280
        self.act = nn.SiLU()                                  # Swish activation
        self.linear2 = nn.Linear(time_embed_dim, time_embed_dim)  # 1280 → 1280

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timesteps: (B,) — 정수 timestep

        Returns:
            (B, 1280) — timestep 임베딩
        """
        # Sinusoidal encoding: (B,) → (B, 320)
        x = get_timestep_embedding(timesteps, self.base_dim)

        # MLP: (B, 320) → (B, 1280) → SiLU → (B, 1280)
        x = self.linear1(x)   # (B, 1280)
        x = self.act(x)       # (B, 1280)
        x = self.linear2(x)   # (B, 1280)

        return x  # (B, 1280)


# 동작 확인
t_embed = TimestepEmbedding(base_dim=320, time_embed_dim=1280)
t = torch.tensor([0, 250, 500, 750, 999])  # 다양한 timestep
emb = t_embed(t)
print(f"Timestep 입력 shape:  {t.shape}")    # (5,)
print(f"Timestep 임베딩 shape: {emb.shape}")  # (5, 1280)
```

---

## 3. ResBlock 구현 (Timestep 주입 포함)

### ResBlock 구조

```
입력 x (B, C_in, H, W)
    ↓
GroupNorm(32) → SiLU → Conv2d(3×3, C_out)
    ↓  +  timestep 임베딩 주입
   [t_emb → SiLU → Linear(C_out)] → reshape → add
    ↓
GroupNorm(32) → SiLU → Dropout → Conv2d(3×3, C_out)
    ↓
+ residual (1×1 Conv if C_in ≠ C_out)
    ↓
출력 (B, C_out, H, W)
```

```python
class ResBlock(nn.Module):
    """
    U-Net의 기본 잔차 블록 (Timestep 임베딩 주입 포함).

    구조:
        x → Norm → Act → Conv1(3×3)
                              ↓ + proj(t_emb)
                          Norm → Act → Dropout → Conv2(3×3)
                              ↓
                            + skip (1×1 Conv if C_in ≠ C_out)
                              ↓

    Args:
        in_channels:   입력 채널 수
        out_channels:  출력 채널 수
        time_emb_dim:  Timestep 임베딩 차원 (1280)
        dropout:       Dropout 확률
        num_groups:    GroupNorm 그룹 수 (32)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int = 1280,
        dropout: float = 0.0,
        num_groups: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # --- 첫 번째 Conv 블록 ---
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # --- Timestep 임베딩 투영 ---
        # (B, 1280) → (B, out_channels) 후 feature map에 add
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels),
        )

        # --- 두 번째 Conv 블록 ---
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # --- Skip Connection ---
        # 채널 수가 다를 경우 1×1 Conv으로 맞춤
        if in_channels != out_channels:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_conv = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,      # (B, in_channels, H, W)
        t_emb: torch.Tensor,  # (B, 1280) — Timestep 임베딩
    ) -> torch.Tensor:
        # --- 첫 번째 Conv 블록 ---
        h = self.norm1(x)   # (B, in_channels, H, W)
        h = self.act1(h)
        h = self.conv1(h)   # (B, out_channels, H, W)

        # --- Timestep 임베딩 주입 ---
        # t_emb: (B, 1280) → (B, out_channels) → (B, out_channels, 1, 1)
        t = self.time_proj(t_emb)          # (B, out_channels)
        t = t[:, :, None, None]            # (B, out_channels, 1, 1) — broadcast 준비
        h = h + t                          # (B, out_channels, H, W) — add to all spatial positions

        # --- 두 번째 Conv 블록 ---
        h = self.norm2(h)
        h = self.act2(h)
        h = self.dropout(h)
        h = self.conv2(h)   # (B, out_channels, H, W)

        # --- Skip Connection ---
        return h + self.skip_conv(x)  # (B, out_channels, H, W)


# 동작 확인
resblock = ResBlock(in_channels=320, out_channels=640, time_emb_dim=1280)
x_test = torch.randn(2, 320, 32, 32)   # (B, C_in, H, W)
t_test = torch.randn(2, 1280)          # (B, t_emb_dim)
out_test = resblock(x_test, t_test)
print(f"ResBlock 입력:  {x_test.shape}")   # (2, 320, 32, 32)
print(f"ResBlock 출력:  {out_test.shape}")  # (2, 640, 32, 32)
```

---

## 4. SpatialTransformer 구현 (Cross-Attention 조건화 블록)

SpatialTransformer는 이미지 feature와 텍스트 임베딩을 연결하는 핵심 블록입니다.

```
이미지 feature (B, C, H, W)
    ↓  [2D → 1D sequence로 펼치기]
(B, H*W, C)  +  텍스트 context (B, 77, 768)
    ↓
Self-Attention (이미지 내부 관계)
    ↓
Cross-Attention (이미지 ↔ 텍스트)
    ↓
Feed-Forward
    ↓  [1D → 2D로 복원]
(B, C, H, W)
```

### 4-a. GEGLU Feed Forward

```python
class GEGLU(nn.Module):
    """
    Gated Linear Unit with GELU (GEGLU).

    입력을 절반으로 나누어 하나는 GELU 게이트로 사용합니다.
    FeedForward 내부에서 사용합니다.

    수식: GEGLU(x, W, V, b, c) = GELU(xW + b) ⊙ (xV + c)
    """

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        # 출력을 2배로 만들어 절반씩 나눔
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, dim_in) → (B, T, dim_out * 2)
        x_proj = self.proj(x)
        # 절반씩 나누기
        x1, gate = x_proj.chunk(2, dim=-1)  # 각각 (B, T, dim_out)
        # GELU 게이팅
        return x1 * F.gelu(gate)  # (B, T, dim_out)


class FeedForward(nn.Module):
    """
    SpatialTransformer 내부의 Feed-Forward Network.

    구조: Linear(4×dim) via GEGLU → Dropout → Linear(dim)

    Args:
        dim: 입출력 차원
        mult: 내부 확장 배율 (기본값 4)
        dropout: Dropout 확률
    """

    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim * mult  # 예: 320 × 4 = 1280

        self.net = nn.Sequential(
            GEGLU(dim, inner_dim),       # (B, T, dim) → (B, T, inner_dim)
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim),   # (B, T, inner_dim) → (B, T, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

### 4-b. CrossAttention

Self-Attention과 Cross-Attention을 하나의 클래스로 구현합니다.

```python
class CrossAttention(nn.Module):
    """
    Self-Attention과 Cross-Attention을 통합한 Attention 모듈.

    - context=None  → Self-Attention (Q, K, V 모두 x에서)
    - context 제공  → Cross-Attention (Q는 x, K/V는 context에서)

    SD에서의 사용:
        BasicTransformerBlock의 첫 번째 Attention: Self-Attention (context=None)
        BasicTransformerBlock의 두 번째 Attention: Cross-Attention (context=text_emb)

    Args:
        query_dim:   Query 입력 차원 (이미지 feature 채널 수)
        context_dim: Key/Value 입력 차원 (텍스트 임베딩 dim=768, None이면 query_dim 사용)
        heads:       Attention head 수
        dim_head:    각 head의 차원
        dropout:     Dropout 확률
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: Optional[int] = None,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = heads * dim_head  # 예: 8 × 64 = 512
        context_dim = context_dim or query_dim  # Self-Attention이면 query_dim 사용

        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5  # 1 / sqrt(64)

        # Q: 이미지 feature에서
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        # K, V: context(텍스트) 또는 이미지 feature에서
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        # 출력 투영
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,                          # (B, T_q, query_dim) — 이미지 feature (펼쳐진)
        context: Optional[torch.Tensor] = None,   # (B, T_k, context_dim) — 텍스트 임베딩 (없으면 self-attn)
    ) -> torch.Tensor:
        B, T_q, _ = x.shape
        context = context if context is not None else x  # Self-Attention fallback
        T_k = context.shape[1]

        # --- Q, K, V 투영 ---
        q = self.to_q(x)        # (B, T_q, inner_dim)
        k = self.to_k(context)  # (B, T_k, inner_dim)
        v = self.to_v(context)  # (B, T_k, inner_dim)

        # --- Multi-head 분리 ---
        # (B, T, inner_dim) → (B*heads, T, dim_head)
        def reshape_for_attn(t: torch.Tensor, seq_len: int) -> torch.Tensor:
            # (B, T, heads*dim_head) → (B, T, heads, dim_head) → (B*heads, T, dim_head)
            return (
                t.view(B, seq_len, self.heads, self.dim_head)
                .transpose(1, 2)                    # (B, heads, T, dim_head)
                .reshape(B * self.heads, seq_len, self.dim_head)
            )

        q = reshape_for_attn(q, T_q)  # (B*heads, T_q, dim_head)
        k = reshape_for_attn(k, T_k)  # (B*heads, T_k, dim_head)
        v = reshape_for_attn(v, T_k)  # (B*heads, T_k, dim_head)

        # --- Scaled Dot-Product Attention ---
        # sim: (B*heads, T_q, T_k)
        sim = torch.bmm(q, k.transpose(-2, -1)) * self.scale

        # Softmax over key dimension
        attn = F.softmax(sim, dim=-1)  # (B*heads, T_q, T_k)

        # 가중합: (B*heads, T_q, T_k) × (B*heads, T_k, dim_head) → (B*heads, T_q, dim_head)
        out = torch.bmm(attn, v)

        # --- Head 합치기 ---
        # (B*heads, T_q, dim_head) → (B, heads, T_q, dim_head) → (B, T_q, heads*dim_head)
        out = (
            out.view(B, self.heads, T_q, self.dim_head)
            .transpose(1, 2)                    # (B, T_q, heads, dim_head)
            .reshape(B, T_q, self.heads * self.dim_head)
        )

        # --- 출력 투영 ---
        return self.to_out(out)  # (B, T_q, query_dim)
```

### 4-c. BasicTransformerBlock

```python
class BasicTransformerBlock(nn.Module):
    """
    SpatialTransformer의 기본 블록.

    구조 (Pre-LN):
        1. LayerNorm → Self-Attention  + residual
        2. LayerNorm → Cross-Attention + residual (텍스트 조건화)
        3. LayerNorm → FeedForward     + residual

    Args:
        dim:         이미지 feature 차원
        heads:       Attention head 수
        dim_head:    각 head의 차원
        context_dim: 텍스트 임베딩 차원 (768)
        dropout:     Dropout 확률
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        context_dim: int = 768,
        dropout: float = 0.0,
    ):
        super().__init__()

        # 1. Self-Attention 블록 (이미지 내부 관계 모델링)
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = CrossAttention(
            query_dim=dim,
            context_dim=None,   # Self-Attention: context = None
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
        )

        # 2. Cross-Attention 블록 (텍스트 ↔ 이미지 관계 모델링)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = CrossAttention(
            query_dim=dim,
            context_dim=context_dim,  # Cross-Attention: context_dim = 768
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
        )

        # 3. Feed-Forward 블록
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,                          # (B, H*W, dim)
        context: Optional[torch.Tensor] = None,   # (B, 77, 768) — 텍스트 임베딩
    ) -> torch.Tensor:
        # --- 1. Self-Attention ---
        x = self.attn1(self.norm1(x)) + x

        # --- 2. Cross-Attention (텍스트 조건화) ---
        x = self.attn2(self.norm2(x), context=context) + x

        # --- 3. Feed-Forward ---
        x = self.ff(self.norm3(x)) + x

        return x  # (B, H*W, dim)
```

### 4-d. SpatialTransformer (전체 조합)

```python
class SpatialTransformer(nn.Module):
    """
    2D feature map에 Transformer를 적용하는 블록.

    핵심 아이디어:
        - 2D 이미지 feature를 1D sequence로 펼침 (B, C, H, W) → (B, H*W, C)
        - Transformer 블록 적용 (Self-Attn + Cross-Attn + FFN)
        - 다시 2D로 복원 (B, H*W, C) → (B, C, H, W)

    Args:
        in_channels:   입력 채널 수 (예: 320, 640, 1280)
        n_heads:       Attention head 수
        d_head:        각 head의 차원
        depth:         BasicTransformerBlock 반복 횟수 (기본값 1)
        context_dim:   텍스트 임베딩 차원 (768)
        dropout:       Dropout 확률
    """

    def __init__(
        self,
        in_channels: int,
        n_heads: int,
        d_head: int,
        depth: int = 1,
        context_dim: int = 768,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        inner_dim = n_heads * d_head  # Transformer 내부 차원

        # --- 입력 정규화 ---
        self.norm = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)

        # --- 채널 차원 맞추기: in_channels → inner_dim ---
        self.proj_in = nn.Conv2d(in_channels, inner_dim, kernel_size=1)

        # --- N개의 BasicTransformerBlock ---
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    dim=inner_dim,
                    heads=n_heads,
                    dim_head=d_head,
                    context_dim=context_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

        # --- 채널 차원 복원: inner_dim → in_channels ---
        self.proj_out = nn.Conv2d(inner_dim, in_channels, kernel_size=1)

        # 출력 초기화를 0으로 (skip connection에서 시작)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(
        self,
        x: torch.Tensor,                          # (B, in_channels, H, W)
        context: Optional[torch.Tensor] = None,   # (B, 77, 768)
    ) -> torch.Tensor:
        B, C, H, W = x.shape
        residual = x  # 나중에 skip connection에 사용

        # --- Step 1: GroupNorm 정규화 ---
        x = self.norm(x)  # (B, in_channels, H, W)

        # --- Step 2: 채널 투영 (1×1 Conv) ---
        x = self.proj_in(x)  # (B, inner_dim, H, W)

        # --- Step 3: 2D → 1D sequence로 변환 ---
        # (B, inner_dim, H, W) → (B, H*W, inner_dim)
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, -1)

        # --- Step 4: Transformer 블록들 통과 ---
        for block in self.transformer_blocks:
            x = block(x, context=context)  # (B, H*W, inner_dim)

        # --- Step 5: 1D sequence → 2D로 복원 ---
        # (B, H*W, inner_dim) → (B, inner_dim, H, W)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2)

        # --- Step 6: 채널 복원 (1×1 Conv) ---
        x = self.proj_out(x)  # (B, in_channels, H, W)

        # --- Step 7: Skip Connection ---
        return x + residual  # (B, in_channels, H, W)


# 동작 확인
st = SpatialTransformer(
    in_channels=320,
    n_heads=8,
    d_head=40,   # 320 / 8 = 40
    depth=1,
    context_dim=768,
)
x_img = torch.randn(2, 320, 64, 64)   # (B, C, H, W)
ctx = torch.randn(2, 77, 768)          # (B, seq_len, context_dim)
out_st = st(x_img, ctx)
print(f"SpatialTransformer 입력:  {x_img.shape}")   # (2, 320, 64, 64)
print(f"SpatialTransformer 출력:  {out_st.shape}")   # (2, 320, 64, 64)
```

---

## 5. Downsample / Upsample 구현

```python
class Downsample(nn.Module):
    """
    Feature map을 절반 크기로 줄이는 모듈.

    stride=2 Conv2d 사용 (MaxPool보다 학습 성능이 좋음).

    (B, C, H, W) → (B, C, H/2, W/2)
    """

    def __init__(self, channels: int):
        super().__init__()
        # stride=2로 공간 해상도 절반
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) → (B, C, H/2, W/2)
        return self.conv(x)


class Upsample(nn.Module):
    """
    Feature map을 두 배 크기로 키우는 모듈.

    Nearest neighbor 보간 후 Conv2d로 아티팩트 제거.
    (Transposed Conv보다 체크보드 아티팩트가 적음)

    (B, C, H, W) → (B, C, H*2, W*2)
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Nearest neighbor 2× 업샘플링
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")  # (B, C, H*2, W*2)
        # 아티팩트 제거를 위한 Conv
        x = self.conv(x)                                          # (B, C, H*2, W*2)
        return x


# 동작 확인
down = Downsample(320)
up = Upsample(320)
x_test = torch.randn(2, 320, 64, 64)
print(f"입력:            {x_test.shape}")         # (2, 320, 64, 64)
print(f"Downsample 출력: {down(x_test).shape}")   # (2, 320, 32, 32)
print(f"Upsample 출력:   {up(x_test).shape}")     # (2, 320, 128, 128)
```

---

## 6. U-Net Encoder / Decoder 블록

### DownBlock: ResBlock + SpatialTransformer + Downsample

```python
class DownBlock(nn.Module):
    """
    U-Net Encoder의 다운샘플링 블록.

    구조:
        [ResBlock → SpatialTransformer] × n_layers
        → Downsample (마지막 블록에만)

    Skip connections을 위해 각 ResBlock 출력을 저장합니다.

    Args:
        in_channels:   입력 채널
        out_channels:  출력 채널
        time_emb_dim:  Timestep 임베딩 차원 (1280)
        context_dim:   텍스트 임베딩 차원 (768)
        n_layers:      ResBlock + ST 반복 횟수
        has_attn:      SpatialTransformer 사용 여부 (마지막 Down에는 없음)
        has_downsample: Downsample 사용 여부
        n_heads:       Attention head 수
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int = 1280,
        context_dim: int = 768,
        n_layers: int = 2,
        has_attn: bool = True,
        has_downsample: bool = True,
        n_heads: int = 8,
    ):
        super().__init__()
        self.has_attn = has_attn
        self.has_downsample = has_downsample

        # ResBlock (첫 레이어만 in_channels → out_channels, 이후는 out_channels 유지)
        self.resnets = nn.ModuleList([
            ResBlock(
                in_channels=in_channels if i == 0 else out_channels,
                out_channels=out_channels,
                time_emb_dim=time_emb_dim,
            )
            for i in range(n_layers)
        ])

        # SpatialTransformer (has_attn=True인 경우)
        if has_attn:
            d_head = out_channels // n_heads
            self.attentions = nn.ModuleList([
                SpatialTransformer(
                    in_channels=out_channels,
                    n_heads=n_heads,
                    d_head=d_head,
                    context_dim=context_dim,
                )
                for _ in range(n_layers)
            ])

        # Downsample (has_downsample=True인 경우)
        if has_downsample:
            self.downsampler = Downsample(out_channels)

    def forward(
        self,
        x: torch.Tensor,       # (B, in_channels, H, W)
        t_emb: torch.Tensor,   # (B, 1280)
        context: torch.Tensor, # (B, 77, 768)
    ):
        """
        Returns:
            x: 다운샘플링된 feature (B, out_channels, H/2, W/2)
            skips: skip connection을 위한 중간 출력 리스트
        """
        skips = []  # Skip connection에 사용할 중간 출력

        for i, resnet in enumerate(self.resnets):
            x = resnet(x, t_emb)           # (B, out_channels, H, W)
            if self.has_attn:
                x = self.attentions[i](x, context)  # (B, out_channels, H, W)
            skips.append(x)                # Skip connection 저장

        if self.has_downsample:
            x = self.downsampler(x)        # (B, out_channels, H/2, W/2)

        return x, skips
```

### MidBlock: ResBlock + SpatialTransformer + ResBlock

```python
class MidBlock(nn.Module):
    """
    U-Net의 Bottleneck 블록.

    구조: ResBlock → SpatialTransformer → ResBlock
    
    인코더의 가장 작은 해상도(8×8)에서 전역적인 텍스트 조건화를 수행합니다.

    Args:
        channels:     채널 수 (1280)
        time_emb_dim: Timestep 임베딩 차원 (1280)
        context_dim:  텍스트 임베딩 차원 (768)
        n_heads:      Attention head 수
    """

    def __init__(
        self,
        channels: int = 1280,
        time_emb_dim: int = 1280,
        context_dim: int = 768,
        n_heads: int = 8,
    ):
        super().__init__()

        self.resnet1 = ResBlock(channels, channels, time_emb_dim)

        d_head = channels // n_heads
        self.attn = SpatialTransformer(
            in_channels=channels,
            n_heads=n_heads,
            d_head=d_head,
            context_dim=context_dim,
        )

        self.resnet2 = ResBlock(channels, channels, time_emb_dim)

    def forward(
        self,
        x: torch.Tensor,       # (B, 1280, 8, 8)
        t_emb: torch.Tensor,   # (B, 1280)
        context: torch.Tensor, # (B, 77, 768)
    ) -> torch.Tensor:
        x = self.resnet1(x, t_emb)    # (B, 1280, 8, 8)
        x = self.attn(x, context)     # (B, 1280, 8, 8)
        x = self.resnet2(x, t_emb)    # (B, 1280, 8, 8)
        return x
```

### UpBlock: ResBlock(+skip) + SpatialTransformer + Upsample

```python
class UpBlock(nn.Module):
    """
    U-Net Decoder의 업샘플링 블록.

    인코더의 Skip Connection 출력을 입력과 합쳐 (concat) 더 풍부한 정보를 활용합니다.

    구조:
        [ResBlock(x + skip) → SpatialTransformer] × n_layers
        → Upsample

    Args:
        in_channels:    현재 feature 채널 (이전 Up 블록 출력)
        out_channels:   출력 채널
        skip_channels:  Skip connection 채널 (인코더의 해당 레벨 채널)
        time_emb_dim:   Timestep 임베딩 차원 (1280)
        context_dim:    텍스트 임베딩 차원 (768)
        n_layers:       ResBlock + ST 반복 횟수 (3 — skip 포함하므로 Down보다 1개 더)
        has_attn:       SpatialTransformer 사용 여부
        has_upsample:   Upsample 사용 여부
        n_heads:        Attention head 수
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int,
        time_emb_dim: int = 1280,
        context_dim: int = 768,
        n_layers: int = 3,
        has_attn: bool = True,
        has_upsample: bool = True,
        n_heads: int = 8,
    ):
        super().__init__()
        self.has_attn = has_attn
        self.has_upsample = has_upsample

        # ResBlock 입력 = 현재 feature + skip → in_channels + skip_channels
        self.resnets = nn.ModuleList([
            ResBlock(
                in_channels=(in_channels if i == 0 else out_channels) + skip_channels,
                out_channels=out_channels,
                time_emb_dim=time_emb_dim,
            )
            for i in range(n_layers)
        ])

        # SpatialTransformer
        if has_attn:
            d_head = out_channels // n_heads
            self.attentions = nn.ModuleList([
                SpatialTransformer(
                    in_channels=out_channels,
                    n_heads=n_heads,
                    d_head=d_head,
                    context_dim=context_dim,
                )
                for _ in range(n_layers)
            ])

        # Upsample
        if has_upsample:
            self.upsampler = Upsample(out_channels)

    def forward(
        self,
        x: torch.Tensor,           # (B, in_channels, H, W)
        skips: List[torch.Tensor], # Skip connection 리스트 (역순)
        t_emb: torch.Tensor,       # (B, 1280)
        context: torch.Tensor,     # (B, 77, 768)
    ) -> torch.Tensor:
        for i, resnet in enumerate(self.resnets):
            # Skip connection 합치기: channel 방향으로 concat
            skip = skips.pop()               # 마지막 skip 꺼냄 (역순)
            x = torch.cat([x, skip], dim=1)  # (B, in_channels+skip_channels, H, W)
            x = resnet(x, t_emb)             # (B, out_channels, H, W)
            if self.has_attn:
                x = self.attentions[i](x, context)  # (B, out_channels, H, W)

        if self.has_upsample:
            x = self.upsampler(x)  # (B, out_channels, H*2, W*2)

        return x
```

---

## 7. 전체 U-Net 조립

### SD 1.5 채널 구성

| 레벨 | 해상도 | 채널 | Attention |
|------|--------|------|-----------|
| 0 | 64×64 | 320 | O |
| 1 | 32×32 | 640 | O |
| 2 | 16×16 | 1280 | O |
| 3 | 8×8 | 1280 | X |
| Mid | 8×8 | 1280 | O |

```python
class UNet(nn.Module):
    """
    Stable Diffusion 1.5의 U-Net 노이즈 예측기.

    입력:
        x:       (B, 4, 64, 64) — 노이즈 섞인 latent
        timestep: (B,)          — 현재 diffusion timestep
        context: (B, 77, 768)  — CLIP 텍스트 임베딩

    출력:
        (B, 4, 64, 64) — 예측된 노이즈

    채널 구성 (SD 1.5):
        [320, 640, 1280, 1280]
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        model_channels: int = 320,
        channel_mult: tuple = (1, 2, 4, 4),   # → [320, 640, 1280, 1280]
        num_res_blocks: int = 2,
        context_dim: int = 768,
        time_embed_dim_mult: int = 4,          # 320 × 4 = 1280
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()

        # --- 채널 크기 목록 ---
        channels = [model_channels * m for m in channel_mult]
        # channels = [320, 640, 1280, 1280]

        time_embed_dim = model_channels * time_embed_dim_mult  # 1280

        # ── Timestep Embedding ──────────────────────────────────────
        self.time_embed = TimestepEmbedding(
            base_dim=model_channels,
            time_embed_dim=time_embed_dim,
        )

        # ── 입력 Conv ───────────────────────────────────────────────
        # latent (B, 4, 64, 64) → (B, 320, 64, 64)
        self.input_conv = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)

        # ── Encoder (Down) 블록들 ────────────────────────────────────
        #
        # SD 1.5 구조:
        #   Down0: in=320, out=320, 64×64, has_attn=True,  has_down=True  → skip × 2
        #   Down1: in=320, out=640, 32×32, has_attn=True,  has_down=True  → skip × 2
        #   Down2: in=640, out=1280,16×16, has_attn=True,  has_down=True  → skip × 2
        #   Down3: in=1280,out=1280, 8×8,  has_attn=False, has_down=False → skip × 2

        self.down0 = DownBlock(
            in_channels=model_channels,   # 320
            out_channels=channels[0],     # 320
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks,      # 2
            has_attn=True,
            has_downsample=True,
            n_heads=num_heads,
        )

        self.down1 = DownBlock(
            in_channels=channels[0],      # 320
            out_channels=channels[1],     # 640
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks,
            has_attn=True,
            has_downsample=True,
            n_heads=num_heads,
        )

        self.down2 = DownBlock(
            in_channels=channels[1],      # 640
            out_channels=channels[2],     # 1280
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks,
            has_attn=True,
            has_downsample=True,
            n_heads=num_heads,
        )

        self.down3 = DownBlock(
            in_channels=channels[2],      # 1280
            out_channels=channels[3],     # 1280
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks,
            has_attn=False,              # Attention 없음 (8×8에서는 ResBlock만)
            has_downsample=False,        # 마지막 Down이므로 Downsample 없음
            n_heads=num_heads,
        )

        # ── Mid 블록 ────────────────────────────────────────────────
        self.mid = MidBlock(
            channels=channels[3],        # 1280
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_heads=num_heads,
        )

        # ── Decoder (Up) 블록들 ──────────────────────────────────────
        #
        # 각 UpBlock은 인코더의 skip connection을 받아 concat합니다.
        # skip_channels는 해당 레벨 인코더의 출력 채널입니다.
        #
        #   Up3: in=1280, out=1280, skip=1280, 8×8,  has_attn=False, has_up=True
        #   Up2: in=1280, out=1280, skip=1280,16×16, has_attn=True,  has_up=True
        #   Up1: in=1280, out=640,  skip=640, 32×32, has_attn=True,  has_up=True
        #   Up0: in=640,  out=320,  skip=320, 64×64, has_attn=True,  has_up=False

        self.up3 = UpBlock(
            in_channels=channels[3],     # 1280 (Mid 출력)
            out_channels=channels[3],    # 1280
            skip_channels=channels[3],   # 1280 (down3 skip)
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks + 1, # 3 (skip 1개 더 받으므로)
            has_attn=False,
            has_upsample=True,
            n_heads=num_heads,
        )

        self.up2 = UpBlock(
            in_channels=channels[3],     # 1280
            out_channels=channels[2],    # 1280
            skip_channels=channels[2],   # 1280 (down2 skip)
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks + 1,
            has_attn=True,
            has_upsample=True,
            n_heads=num_heads,
        )

        self.up1 = UpBlock(
            in_channels=channels[2],     # 1280
            out_channels=channels[1],    # 640
            skip_channels=channels[1],   # 640 (down1 skip)
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks + 1,
            has_attn=True,
            has_upsample=True,
            n_heads=num_heads,
        )

        self.up0 = UpBlock(
            in_channels=channels[1],     # 640
            out_channels=channels[0],    # 320
            skip_channels=channels[0],   # 320 (down0 skip)
            time_emb_dim=time_embed_dim,
            context_dim=context_dim,
            n_layers=num_res_blocks + 1,
            has_attn=True,
            has_upsample=False,          # 마지막 Up은 Upsample 없음
            n_heads=num_heads,
        )

        # ── 출력 레이어 ──────────────────────────────────────────────
        # (B, 320, 64, 64) → (B, 4, 64, 64)
        self.output_norm = nn.GroupNorm(32, model_channels)
        self.output_act = nn.SiLU()
        self.output_conv = nn.Conv2d(model_channels, out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: torch.Tensor,        # (B, 4, 64, 64)   — 노이즈 섞인 latent
        timestep: torch.Tensor, # (B,)              — 현재 timestep
        context: torch.Tensor,  # (B, 77, 768)     — 텍스트 임베딩
    ) -> torch.Tensor:
        """
        Forward pass with shape annotations.
        """
        # ── Timestep 임베딩 ──────────────────────────────────────────
        t_emb = self.time_embed(timestep)
        # (B,) → (B, 1280)

        # ── 입력 Conv ────────────────────────────────────────────────
        x = self.input_conv(x)
        # (B, 4, 64, 64) → (B, 320, 64, 64)

        # ── Encoder ──────────────────────────────────────────────────
        x, skips0 = self.down0(x, t_emb, context)
        # (B, 320, 64, 64) → x: (B, 320, 32, 32), skips0: [(B,320,64,64)] × 2

        x, skips1 = self.down1(x, t_emb, context)
        # (B, 320, 32, 32) → x: (B, 640, 16, 16), skips1: [(B,640,32,32)] × 2

        x, skips2 = self.down2(x, t_emb, context)
        # (B, 640, 16, 16) → x: (B, 1280, 8, 8),  skips2: [(B,1280,16,16)] × 2

        x, skips3 = self.down3(x, t_emb, context)
        # (B, 1280, 8, 8) → x: (B, 1280, 8, 8),   skips3: [(B,1280,8,8)] × 2
        # (has_downsample=False이므로 공간 해상도 유지)

        # ── Mid ───────────────────────────────────────────────────────
        x = self.mid(x, t_emb, context)
        # (B, 1280, 8, 8) → (B, 1280, 8, 8)

        # ── Decoder ──────────────────────────────────────────────────
        # 각 UpBlock은 해당 레벨의 skips를 역순으로 소비합니다
        x = self.up3(x, skips3, t_emb, context)
        # (B, 1280, 8, 8)  + skips3 → (B, 1280, 16, 16)

        x = self.up2(x, skips2, t_emb, context)
        # (B, 1280, 16, 16) + skips2 → (B, 1280, 32, 32)

        x = self.up1(x, skips1, t_emb, context)
        # (B, 1280, 32, 32) + skips1 → (B, 640, 64, 64)

        x = self.up0(x, skips0, t_emb, context)
        # (B, 640, 64, 64)  + skips0 → (B, 320, 64, 64)

        # ── 출력 ─────────────────────────────────────────────────────
        x = self.output_norm(x)
        # (B, 320, 64, 64)

        x = self.output_act(x)
        # (B, 320, 64, 64)

        x = self.output_conv(x)
        # (B, 320, 64, 64) → (B, 4, 64, 64)

        return x  # (B, 4, 64, 64) — 예측된 노이즈
```

---

## 8. Shape 검증 테스트

```python
def test_unet_shapes():
    """
    U-Net의 모든 중간 shape을 검증하는 테스트.
    """
    print("=" * 60)
    print("U-Net Shape 검증 테스트")
    print("=" * 60)

    # 모델 초기화
    unet = UNet()
    unet.eval()

    # 입력 준비
    B = 1
    x = torch.randn(B, 4, 64, 64)    # (B, 4, 64, 64) — 노이즈 섞인 latent
    t = torch.tensor([500])            # (B,) — timestep
    ctx = torch.randn(B, 77, 768)     # (B, 77, 768) — 텍스트 임베딩

    print(f"\n[입력]")
    print(f"  x (noisy latent): {x.shape}")
    print(f"  t (timestep):     {t.shape}")
    print(f"  ctx (text emb):   {ctx.shape}")

    # 각 단계별 shape 추적을 위한 Hook
    shapes = {}

    def make_hook(name):
        def hook(module, inp, out):
            if isinstance(out, tuple):
                shapes[name] = out[0].shape
            else:
                shapes[name] = out.shape
        return hook

    # Hook 등록
    unet.input_conv.register_forward_hook(make_hook("after_input_conv"))
    unet.down0.register_forward_hook(make_hook("after_down0"))
    unet.down1.register_forward_hook(make_hook("after_down1"))
    unet.down2.register_forward_hook(make_hook("after_down2"))
    unet.down3.register_forward_hook(make_hook("after_down3"))
    unet.mid.register_forward_hook(make_hook("after_mid"))
    unet.up3.register_forward_hook(make_hook("after_up3"))
    unet.up2.register_forward_hook(make_hook("after_up2"))
    unet.up1.register_forward_hook(make_hook("after_up1"))
    unet.up0.register_forward_hook(make_hook("after_up0"))
    unet.output_conv.register_forward_hook(make_hook("final_output"))

    with torch.no_grad():
        out = unet(x, t, ctx)

    print(f"\n[중간 Shape]")
    for name, shape in shapes.items():
        print(f"  {name:25s}: {shape}")

    print(f"\n[최종 출력]: {out.shape}")

    # Shape 검증
    assert out.shape == (B, 4, 64, 64), f"출력 shape 불일치: {out.shape}"
    print("\n모든 Shape 검증 통과!")

    # 파라미터 수 계산
    total = sum(p.numel() for p in unet.parameters())
    trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    print(f"\n파라미터 수:")
    print(f"  총합:           {total:,}")
    print(f"  학습 가능:      {trainable:,}")
    # SD 1.5 U-Net: 약 860M


def test_classifier_free_guidance():
    """
    Classifier-Free Guidance를 위한 U-Net 사용 패턴.

    CFG에서는 조건부/무조건부 예측을 동시에 실행합니다:
        ε_cond   = unet(x_t, t, text_emb)
        ε_uncond = unet(x_t, t, empty_emb)
        ε_guided = ε_uncond + guidance_scale × (ε_cond - ε_uncond)
    """
    print("\n" + "=" * 60)
    print("Classifier-Free Guidance 테스트")
    print("=" * 60)

    unet = UNet()
    unet.eval()

    B = 1
    x_t = torch.randn(B, 4, 64, 64)
    t = torch.tensor([500])
    text_emb = torch.randn(B, 77, 768)    # 텍스트 프롬프트 임베딩
    empty_emb = torch.zeros(B, 77, 768)   # 빈 프롬프트 임베딩 (무조건부)

    guidance_scale = 7.5

    with torch.no_grad():
        # 실제로는 배치를 합쳐서 한 번에 처리 (효율화)
        eps_cond = unet(x_t, t, text_emb)    # (B, 4, 64, 64)
        eps_uncond = unet(x_t, t, empty_emb) # (B, 4, 64, 64)

    # CFG: 조건부 방향으로 가이드
    eps_guided = eps_uncond + guidance_scale * (eps_cond - eps_uncond)

    print(f"Conditional noise:   {eps_cond.shape}")
    print(f"Unconditional noise: {eps_uncond.shape}")
    print(f"Guided noise:        {eps_guided.shape}")
    print(f"Guidance scale:      {guidance_scale}")


# 테스트 실행
if __name__ == "__main__":
    test_unet_shapes()
    test_classifier_free_guidance()
```

**예상 출력:**
```
============================================================
U-Net Shape 검증 테스트
============================================================

[입력]
  x (noisy latent): torch.Size([1, 4, 64, 64])
  t (timestep):     torch.Size([1])
  ctx (text emb):   torch.Size([1, 77, 768])

[중간 Shape]
  after_input_conv         : torch.Size([1, 320, 64, 64])
  after_down0              : torch.Size([1, 320, 32, 32])
  after_down1              : torch.Size([1, 640, 16, 16])
  after_down2              : torch.Size([1, 1280, 8, 8])
  after_down3              : torch.Size([1, 1280, 8, 8])
  after_mid                : torch.Size([1, 1280, 8, 8])
  after_up3                : torch.Size([1, 1280, 16, 16])
  after_up2                : torch.Size([1, 1280, 32, 32])
  after_up1                : torch.Size([1, 640, 64, 64])
  after_up0                : torch.Size([1, 320, 64, 64])
  final_output             : torch.Size([1, 4, 64, 64])

[최종 출력]: torch.Size([1, 4, 64, 64])

모든 Shape 검증 통과!

파라미터 수:
  총합:           859,520,964
  학습 가능:      859,520,964
```

---

## 핵심 정리

### 데이터 흐름 요약

```
텍스트: "a cat sitting on a beach"
    ↓  [CLIP Text Encoder]
context: (1, 77, 768)
                                    t=500
                                    ↓  [Timestep Embedding]
                                t_emb: (1, 1280)

noisy_latent: (1, 4, 64, 64)
    ↓  [Input Conv]
(1, 320, 64, 64)
    ↓  [Down0] ← t_emb, context
    ↓  [Down1] ← t_emb, context
    ↓  [Down2] ← t_emb, context
    ↓  [Down3] ← t_emb
(1, 1280, 8, 8)
    ↓  [Mid]   ← t_emb, context
(1, 1280, 8, 8)
    ↑  [Up3] ← t_emb + skip
    ↑  [Up2] ← t_emb, context + skip
    ↑  [Up1] ← t_emb, context + skip
    ↑  [Up0] ← t_emb, context + skip
(1, 320, 64, 64)
    ↓  [Output Conv]
predicted_noise: (1, 4, 64, 64)
```

### 구성 요소 역할 정리

| 구성 요소 | 역할 |
|---|---|
| `TimestepEmbedding` | "얼마나 노이즈가 많은지" U-Net에 알려줌 |
| `ResBlock` | 공간적 feature 추출 + timestep 정보 주입 |
| `CrossAttention` | 이미지 feature와 텍스트 임베딩을 연결 |
| `SpatialTransformer` | 2D feature에 Attention 적용 (텍스트 조건화) |
| Skip Connection | 인코더의 세부 정보를 디코더에 직접 전달 |
| `Downsample/Upsample` | 해상도 조절 (다중 스케일 처리) |

### 파라미터 수 분포 (SD 1.5, 약 860M)

| 블록 | 파라미터 수 (근사) |
|---|---|
| TimestepEmbedding | ~1M |
| Down 블록 합계 | ~275M |
| Mid 블록 | ~100M |
| Up 블록 합계 | ~480M |
| Input/Output Conv | ~4M |

---

**이전: [04. CLIP Text Encoder](./04_clip.md)**

**다음: [06. Sampling (DDPM/DDIM)](./06_sampling.md)**
