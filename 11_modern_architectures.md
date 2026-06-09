# 11. Modern Architectures: SDXL, DiT, Flow Matching

이 튜토리얼에서는 Stable Diffusion의 진화 과정을 다룹니다. SD 1.5에서 출발해 SDXL, SD 3.0/Flux에 이르는 주요 아키텍처 혁신을 코드와 함께 설명합니다.

---

## 1. SDXL (Stable Diffusion XL)

### SD 1.5 대비 주요 변화 요약

SDXL(2023)은 SD 1.5의 직접적 후속이지만, 규모와 품질 면에서 큰 도약을 이뤘습니다.

### U-Net 구조 변화

**SD 1.5 U-Net:**
- 파라미터: ~860M
- 해상도 레벨: 64 → 32 → 16 → 8
- Channel multipliers: [1, 2, 4, 4]
- Cross-attention: 모든 레벨에 존재

**SDXL U-Net:**
- 파라미터: ~2.6B (3배 증가)
- 해상도 레벨: **128 → 64 → 32** (최저 해상도 레벨 제거)
- Channel multipliers: **[1, 2, 4]** (레벨 하나 줄어 최저 해상도 8 제거)
- Cross-attention: 낮은 해상도 레벨(32 이하)에만 집중

```python
# SD 1.5 U-Net 구조 (개략)
sd15_unet_config = {
    "block_out_channels": (320, 640, 1280, 1280),
    "down_block_types": (
        "CrossAttnDownBlock2D",  # 64×64
        "CrossAttnDownBlock2D",  # 32×32
        "CrossAttnDownBlock2D",  # 16×16
        "DownBlock2D",           # 8×8  ← 이 레벨 제거
    ),
    "cross_attention_dim": 768,  # CLIP ViT-L
    "attention_head_dim": 8,
}

# SDXL U-Net 구조 (개략)
sdxl_unet_config = {
    "block_out_channels": (320, 640, 1280),      # 3레벨만
    "down_block_types": (
        "DownBlock2D",           # 128×128 (attention 없음)
        "CrossAttnDownBlock2D",  # 64×64
        "CrossAttnDownBlock2D",  # 32×32
    ),
    "cross_attention_dim": 2048,  # 두 CLIP 결합
    "transformer_layers_per_block": (1, 2, 10),  # 깊은 레벨에 더 많은 transformer
    "attention_head_dim": (5, 10, 20),           # 레벨별 다른 head 수
}
```

### 두 개의 Text Encoder

SDXL은 두 개의 CLIP 모델을 동시에 사용합니다:

| 모델 | 파라미터 | Hidden Size | 역할 |
|------|---------|------------|------|
| OpenAI CLIP ViT-L/14 | 307M | 768 | 기존 SD와 동일 |
| OpenCLIP ViT-bigG/14 | 694M | 1280 | 더 풍부한 의미 표현 |

```python
class SDXLTextEncoder(nn.Module):
    """
    SDXL의 이중 텍스트 인코더.
    두 CLIP 모델의 출력을 채널 차원으로 concatenate.
    """
    def __init__(self, clip_vit_l, clip_vit_g):
        super().__init__()
        self.clip_l = clip_vit_l  # OpenAI CLIP ViT-L, hidden=768
        self.clip_g = clip_vit_g  # OpenCLIP ViT-bigG, hidden=1280

    def forward(self, token_ids_l: torch.Tensor,
                token_ids_g: torch.Tensor) -> tuple:
        """
        Args:
            token_ids_l: (B, 77) for CLIP ViT-L
            token_ids_g: (B, 77) for CLIP ViT-bigG
        
        Returns:
            prompt_embeds: (B, 77, 2048) — U-Net cross-attention에 입력
            pooled_embeds: (B, 1280) — micro-conditioning에 사용
        """
        # ViT-L 인코딩
        out_l = self.clip_l(token_ids_l)
        text_emb_l = out_l.last_hidden_state  # (B, 77, 768)

        # ViT-bigG 인코딩
        out_g = self.clip_g(token_ids_g)
        text_emb_g = out_g.last_hidden_state  # (B, 77, 1280)
        pooled_g = out_g.pooler_output        # (B, 1280) — [EOS] 토큰

        # 두 임베딩을 채널 차원에서 이어붙임
        # (B, 77, 768) + (B, 77, 1280) → (B, 77, 2048)
        prompt_embeds = torch.cat([text_emb_l, text_emb_g], dim=-1)

        return prompt_embeds, pooled_g
```

### Micro-conditioning (크기 조건)

SDXL의 독특한 특성 중 하나입니다. 학습 데이터에 다양한 해상도의 이미지가 있을 때, 원본 이미지 크기를 조건으로 주어 품질을 높입니다.

**학습 시**: 저해상도 이미지를 강제로 업스케일하면 품질이 낮아지므로, 원본 해상도 정보를 모델에 직접 알려줌  
**추론 시**: `original_size=(1024, 1024)`, `crop_coords=(0, 0)`, `target_size=(1024, 1024)` 설정 시 최상의 품질

```python
def get_timestep_embedding(timesteps: torch.Tensor,
                            embedding_dim: int) -> torch.Tensor:
    """
    Sinusoidal positional embedding (DDPM timestep embedding과 동일).
    scalar → (embedding_dim,) vector
    """
    assert len(timesteps.shape) == 1
    half_dim = embedding_dim // 2
    emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]   # (B, half_dim)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # (B, embedding_dim)
    return emb


def add_micro_conditioning(
    t_emb: torch.Tensor,         # (B, 1280) 기존 timestep embedding
    orig_size: tuple,            # (height_orig, width_orig)
    crop_coords: tuple,          # (top, left)
    target_size: tuple,          # (height_target, width_target)
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """
    원본 해상도, 크롭 좌표, 목표 해상도를 sinusoidal embedding으로 변환하여
    timestep embedding에 더함.
    
    Args:
        t_emb: (B, 1280) 기존 timestep embedding
    Returns:
        (B, 1280) micro-conditioning이 반영된 embedding
    """
    # 각 micro-conditioning 값을 256-dim sinusoidal embedding으로 변환
    def embed_scalar(value: int) -> torch.Tensor:
        t = torch.tensor([value] * batch_size, device=device)
        return get_timestep_embedding(t, embedding_dim=256)  # (B, 256)

    h_orig, w_orig = orig_size
    top, left = crop_coords
    h_target, w_target = target_size

    # 6개 값: orig_h, orig_w, crop_top, crop_left, target_h, target_w
    # 각각 256-dim → 총 1536-dim
    micro_cond = torch.cat([
        embed_scalar(h_orig),
        embed_scalar(w_orig),
        embed_scalar(top),
        embed_scalar(left),
        embed_scalar(h_target),
        embed_scalar(w_target),
    ], dim=-1)  # (B, 1536)

    # 1536 → 1280으로 projection (학습 가능한 MLP)
    # 실제 구현에서는 U-Net 내부의 MLP 사용
    # 여기서는 개념 설명을 위한 pseudo-code
    # micro_cond_emb = mlp(micro_cond)  # (B, 1280)

    # pooled text embedding과 함께 adaLN 또는 addition으로 주입
    # t_emb = t_emb + micro_cond_emb  (실제로는 concat 후 projection)
    return t_emb  # 개념 설명용 반환


# SDXL 추론 시 권장 설정
SDXL_INFERENCE_CONFIG = {
    "original_size": (1024, 1024),
    "crop_coords_top_left": (0, 0),
    "target_size": (1024, 1024),
    # 이 설정이 "고품질 1024px 이미지"를 학습한 부분을 활성화
}
```

### SDXL 두 단계 파이프라인 (Base + Refiner)

```
[Base Model] 1024×1024
텍스트 → 노이즈에서 시작
       → 80% 디노이징 (t: 1000 → 200)
       → 중간 품질 잠재 벡터
              │
              ↓
[Refiner Model] 1024×1024
              → 나머지 20% 정밀 디노이징 (t: 200 → 0)
              → 최종 잠재 벡터
              → VAE 디코딩 → 최종 이미지
```

Base 모델이 전반적인 구조와 내용을 담당, Refiner는 세부 텍스처와 디테일을 보강합니다.

---

## 2. DiT (Diffusion Transformer) — SD 3.0 / Flux

### U-Net에서 Transformer로

SD 1.5와 SDXL은 U-Net 기반입니다. SD 3.0(2024)과 Flux(2024)는 **순수 Transformer** 아키텍처로 전환했습니다. 이를 **DiT(Diffusion Transformer)** 라고 합니다.

**변환 과정:**

```
[SD 1.5/SDXL: U-Net 방식]
Latent (B, 4, 64, 64) → Conv 인코더 → 내부 처리 → Conv 디코더 → Latent

[DiT/SD3/Flux: Transformer 방식]
Latent (B, 4, 64, 64) 
    → Patchify (패치 분할)
    → (B, num_patches, patch_dim) 토큰 시퀀스
    → Transformer Blocks
    → Unpatchify (패치 재조합)
    → Latent (B, 4, 64, 64)
```

### Patchify: 이미지를 토큰으로

```python
class Patchify(nn.Module):
    """
    2D 이미지/잠재 벡터를 1D 토큰 시퀀스로 변환.
    ViT와 동일한 방식.
    """
    def __init__(self, patch_size: int = 2, in_channels: int = 4,
                 hidden_size: int = 1152):
        super().__init__()
        self.patch_size = patch_size
        # patch_size×patch_size 패치를 hidden_size 차원으로 embed
        self.proj = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W)  예: (B, 4, 64, 64)
        반환: (B, N, D)   예: (B, 1024, 1152)  — N = (H/p)*(W/p), D = hidden_size
        """
        B, C, H, W = x.shape
        # Conv2d with stride=patch_size effectively patchifies
        x = self.proj(x)          # (B, D, H/p, W/p)
        x = x.flatten(2)          # (B, D, N)
        x = x.transpose(1, 2)     # (B, N, D)
        return x


class Unpatchify(nn.Module):
    """
    토큰 시퀀스를 다시 이미지로 복원.
    """
    def __init__(self, patch_size: int = 2, out_channels: int = 4,
                 hidden_size: int = 1152):
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels
        # hidden_size → patch_size*patch_size*out_channels
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        x: (B, N, D)  — N = (h/p)*(w/p)
        반환: (B, C, H, W)
        """
        x = self.norm(x)
        x = self.linear(x)        # (B, N, p*p*C)
        p = self.patch_size
        C = self.out_channels
        h_p, w_p = h // p, w // p

        x = x.reshape(x.shape[0], h_p, w_p, p, p, C)
        x = x.permute(0, 5, 1, 3, 2, 4)   # (B, C, h_p, p, w_p, p)
        x = x.reshape(x.shape[0], C, h, w)
        return x
```

### adaLN-Zero (Adaptive Layer Normalization)

DiT의 핵심 조건화 메커니즘입니다. 타임스텝 임베딩을 사용하여 LayerNorm의 파라미터를 동적으로 생성합니다.

$$y = (1 + \gamma(t)) \cdot \text{LayerNorm}(x) + \delta(t)$$

그리고 Attention/FFN 출력에 게이팅을 적용:
$$\text{output} = x + \alpha(t) \cdot \text{Attn/FFN}(\text{adaLN}(x, t))$$

**초기화 전략:** $\alpha, \gamma, \delta$를 생성하는 MLP의 마지막 레이어를 0으로 초기화 (Zero initialization). 이 덕분에 학습 초기에는 identity mapping처럼 동작합니다.

```python
class AdaLNZero(nn.Module):
    """
    Adaptive LayerNorm with Zero initialization.
    타임스텝(+ 텍스트 pooled) 임베딩으로 파라미터 생성.
    """
    def __init__(self, hidden_size: int, cond_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        # 6개 값 생성: shift(δ), scale(γ), gate(α) × 2 (Attn + FFN용)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_size, 6 * hidden_size),
        )
        # 마지막 Linear를 0으로 초기화 → 학습 초기에 identity 동작
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: torch.Tensor,
                c: torch.Tensor) -> tuple:
        """
        x: (B, N, D) 토큰
        c: (B, cond_size) 조건 (timestep + pooled text)
        반환: (modulated_x, gate_msa, gate_mlp)
        """
        params = self.adaLN_modulation(c)  # (B, 6*D)
        # chunk: 6 조각으로 분리
        shift_msa, scale_msa, gate_msa, \
        shift_mlp, scale_mlp, gate_mlp = params.chunk(6, dim=-1)
        # (B, D) → (B, 1, D) 브로드캐스트
        shift_msa = shift_msa.unsqueeze(1)
        scale_msa = scale_msa.unsqueeze(1)
        gate_msa  = gate_msa.unsqueeze(1)
        shift_mlp = shift_mlp.unsqueeze(1)
        scale_mlp = scale_mlp.unsqueeze(1)
        gate_mlp  = gate_mlp.unsqueeze(1)

        # adaLN 적용
        x_norm_msa = self.norm(x) * (1 + scale_msa) + shift_msa
        x_norm_mlp = self.norm(x) * (1 + scale_mlp) + shift_mlp

        return x_norm_msa, x_norm_mlp, gate_msa, gate_mlp
```

### MM-DiT (Multi-Modal DiT) — SD 3.0 / Flux

SD 3.0은 이미지 토큰과 텍스트 토큰이 **같은 Attention** 안에서 서로를 볼 수 있는 MM-DiT 구조를 도입했습니다.

```
[기존 U-Net 방식]
이미지 특징 → Cross-Attention ← 텍스트 임베딩 (분리된 두 스트림)

[MM-DiT 방식]  
이미지 토큰 ─┐
              ├→ [이미지 + 텍스트] 공동 Attention → 분리 → 각자 FFN
텍스트 토큰 ─┘
```

두 스트림이 **독립적인 가중치**를 갖지만 **공동 Attention**을 통해 서로 정보를 교환합니다.

```python
class MMDiTBlock(nn.Module):
    """
    MM-DiT 블록: 이미지 토큰과 텍스트 토큰을 함께 처리.
    
    각 스트림은 독립적인 가중치를 가지지만,
    Attention 단계에서 서로를 볼 수 있음.
    """
    def __init__(self, hidden_size: int, num_heads: int,
                 mlp_ratio: float = 4.0, cond_size: int = 1536):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # ── 이미지 스트림 ──────────────────────────────────────────────
        # adaLN-Zero: timestep으로 LayerNorm 파라미터 생성
        self.img_adaLN = AdaLNZero(hidden_size, cond_size)
        self.img_attn_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.img_attn_out  = nn.Linear(hidden_size, hidden_size, bias=False)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
        )

        # ── 텍스트 스트림 ──────────────────────────────────────────────
        # 텍스트 스트림은 단순 LayerNorm 사용 (adaLN 없이도 됨)
        self.txt_norm1 = nn.LayerNorm(hidden_size)
        self.txt_norm2 = nn.LayerNorm(hidden_size)
        self.txt_attn_qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.txt_attn_out  = nn.Linear(hidden_size, hidden_size, bias=False)
        self.txt_mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
        )

    def forward(
        self,
        img_tokens: torch.Tensor,   # (B, N_img, D)
        txt_tokens: torch.Tensor,   # (B, N_txt, D)
        t_emb: torch.Tensor,        # (B, cond_size) timestep + pooled text
    ) -> tuple:
        B = img_tokens.shape[0]

        # ── 이미지 스트림: adaLN 적용 ─────────────────────────────────
        img_norm_msa, img_norm_mlp, gate_msa, gate_mlp = \
            self.img_adaLN(img_tokens, t_emb)

        # ── 텍스트 스트림: 일반 LayerNorm ─────────────────────────────
        txt_norm_msa = self.txt_norm1(txt_tokens)

        # ── 공동 Multi-Head Attention ─────────────────────────────────
        # Q, K, V를 각 스트림에서 독립적으로 계산
        img_qkv = self.img_attn_qkv(img_norm_msa)  # (B, N_img, 3*D)
        txt_qkv = self.txt_attn_qkv(txt_norm_msa)  # (B, N_txt, 3*D)

        # 헤드 차원으로 재형성
        def split_qkv(qkv, n_tokens):
            qkv = qkv.reshape(B, n_tokens, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)  # 각각 (B, N, H, head_dim)
            return q, k, v

        img_q, img_k, img_v = split_qkv(img_qkv, img_tokens.shape[1])
        txt_q, txt_k, txt_v = split_qkv(txt_qkv, txt_tokens.shape[1])

        # 이미지 + 텍스트 토큰을 시퀀스 차원에서 이어붙임
        # → 서로 attention 가능
        q = torch.cat([img_q, txt_q], dim=1)   # (B, N_img+N_txt, H, head_dim)
        k = torch.cat([img_k, txt_k], dim=1)
        v = torch.cat([img_v, txt_v], dim=1)

        # Scaled Dot-Product Attention
        # (B, H, N_total, head_dim) 형태로 변환 후 F.scaled_dot_product_attention
        q = q.permute(0, 2, 1, 3)   # (B, H, N_total, head_dim)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn_out = F.scaled_dot_product_attention(q, k, v)  # (B, H, N_total, head_dim)
        attn_out = attn_out.permute(0, 2, 1, 3)             # (B, N_total, H, head_dim)
        attn_out = attn_out.reshape(B, -1, self.num_heads * self.head_dim)

        # 이미지/텍스트 결과 분리
        n_img = img_tokens.shape[1]
        img_attn_out = self.img_attn_out(attn_out[:, :n_img])
        txt_attn_out = self.txt_attn_out(attn_out[:, n_img:])

        # ── 이미지 잔차 연결 (gated) ──────────────────────────────────
        img_tokens = img_tokens + gate_msa * img_attn_out

        # ── 텍스트 잔차 연결 ──────────────────────────────────────────
        txt_tokens = txt_tokens + txt_attn_out

        # ── 이미지 FFN (gated adaLN) ──────────────────────────────────
        img_tokens = img_tokens + gate_mlp * self.img_mlp(img_norm_mlp)

        # ── 텍스트 FFN ────────────────────────────────────────────────
        txt_tokens = txt_tokens + self.txt_mlp(self.txt_norm2(txt_tokens))

        return img_tokens, txt_tokens


class MMDiT(nn.Module):
    """
    SD 3.0 / Flux 스타일의 MM-DiT 전체 모델.
    """
    def __init__(
        self,
        input_size: int = 64,     # latent spatial size
        patch_size: int = 2,
        in_channels: int = 16,    # SD3는 16채널 VAE 사용
        hidden_size: int = 1536,
        depth: int = 24,          # transformer 블록 수
        num_heads: int = 24,
        text_dim: int = 4096,     # T5 XXL hidden size (SD3의 경우)
        cond_size: int = 1536,    # timestep + pooled text embedding size
    ):
        super().__init__()

        self.patchify = Patchify(patch_size, in_channels, hidden_size)
        self.unpatchify = Unpatchify(patch_size, in_channels, hidden_size)

        num_patches = (input_size // patch_size) ** 2
        # 위치 임베딩 (학습 가능)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size))

        # 텍스트 토큰을 hidden_size로 변환
        self.txt_proj = nn.Linear(text_dim, hidden_size)

        # Transformer 블록들
        self.blocks = nn.ModuleList([
            MMDiTBlock(hidden_size, num_heads, cond_size=cond_size)
            for _ in range(depth)
        ])

        # 최종 출력 레이어 (adaLN + Linear)
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.final_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_size, 2 * hidden_size),
        )
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,           # (B, C, H, W) noisy latent
        t_emb: torch.Tensor,        # (B, cond_size)
        txt_tokens: torch.Tensor,   # (B, N_txt, text_dim)
    ) -> torch.Tensor:
        H, W = x.shape[-2:]

        # 1. Patchify
        img_tokens = self.patchify(x)            # (B, N_img, D)
        img_tokens = img_tokens + self.pos_embed

        # 2. 텍스트 토큰 변환
        txt_tokens = self.txt_proj(txt_tokens)   # (B, N_txt, D)

        # 3. Transformer 블록들
        for block in self.blocks:
            img_tokens, txt_tokens = block(img_tokens, txt_tokens, t_emb)

        # 4. 이미지 토큰만 최종 처리 (텍스트 토큰 버림)
        shift, scale = self.final_modulation(t_emb).chunk(2, dim=-1)
        img_tokens = self.final_norm(img_tokens) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        # 5. Unpatchify → 원래 latent shape 복원
        out = self.unpatchify(img_tokens, H, W)  # (B, C, H, W)
        return out
```

---

## 3. Flow Matching

### DDPM의 한계

DDPM은 복잡한 노이즈 스케줄과 많은 추론 스텝을 필요로 합니다:
- 학습 시: 복잡한 $\bar\alpha_t$ 스케줄, SNR 가중치 등
- 추론 시: 50~1000 DDIM/DDPM 스텝 필요
- 근본 원인: 노이즈에서 데이터로의 경로가 **굴곡진(curved)** 궤적을 따름

### Flow Matching 핵심 아이디어

Flow Matching(Lipman et al., 2022)은 훨씬 단순한 직선 경로를 사용합니다.

**보간(interpolation)으로 노이즈 추가:**
$$x_t = (1 - t) \cdot x_0 + t \cdot \epsilon, \quad t \in [0, 1]$$

여기서:
- $t = 0$: 원본 데이터 $x_0$
- $t = 1$: 순수 가우시안 노이즈 $\epsilon$

**속도 필드(velocity field):**
$$\frac{d x_t}{dt} = v_t = \epsilon - x_0 \quad \text{(상수!)}$$

놀라운 점: 직선 보간이므로 속도가 **일정**합니다. 따라서 학습 목표는:

$$\mathcal{L} = \mathbb{E}_{t \sim \mathcal{U}[0,1],\ x_0,\ \epsilon}\left[\|v_\theta(x_t, t) - (\epsilon - x_0)\|^2\right]$$

### DDPM vs Flow Matching 비교

```
DDPM: 굴곡진 확률 경로
  ε (noise)
    \
     \  ← 복잡한 곡선
      \
       \
        x₀ (data)

Flow Matching: 직선 경로
  ε (noise)
    |
    |  ← 직선! 일정한 속도
    |
    |
    x₀ (data)
```

직선 경로는 **더 적은 스텝**으로도 정확한 샘플링이 가능합니다. ODE 적분 오차가 경로의 곡률에 비례하기 때문입니다.

### Flow Matching 구현

```python
class FlowMatchingScheduler:
    """
    Flow Matching 노이즈 스케줄러.
    
    DDPM과 달리 단순한 선형 보간 사용.
    t=0: 깨끗한 데이터, t=1: 순수 노이즈
    """

    def get_velocity_target(
        self,
        x0: torch.Tensor,     # (B, C, H, W) 원본 데이터
        noise: torch.Tensor,  # (B, C, H, W) 가우시안 노이즈
        t: torch.Tensor,      # (B,) t ∈ [0, 1]
    ) -> torch.Tensor:
        """
        학습 목표 속도: v = ε - x₀ (t와 무관한 상수)
        """
        return noise - x0

    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        시간 t에서의 보간된 샘플:
        x_t = (1-t) * x₀ + t * ε
        """
        t = t.view(-1, 1, 1, 1)  # 브로드캐스트를 위한 reshape
        return (1 - t) * x0 + t * noise

    def euler_step(
        self,
        x_t: torch.Tensor,    # 현재 샘플
        v_pred: torch.Tensor, # 모델이 예측한 속도
        t: float,             # 현재 시간
        dt: float,            # 스텝 크기 (음수: t=1→0 방향)
    ) -> torch.Tensor:
        """
        Euler ODE 적분 한 스텝:
        x_{t+dt} = x_t + v_θ(x_t, t) * dt
        """
        return x_t + v_pred * dt

    def euler_solve(
        self,
        model: nn.Module,
        noise: torch.Tensor,  # (B, C, H, W) 시작점 (t=1, 순수 노이즈)
        context: torch.Tensor,  # 텍스트 조건
        num_steps: int = 20,
    ) -> torch.Tensor:
        """
        Euler 방법으로 ODE 풀기: t=1 → t=0
        
        Flow Matching은 직선 경로이므로 20 스텝으로도 좋은 품질 달성 가능.
        DDPM은 보통 50~1000 스텝 필요.
        """
        x = noise
        dt = -1.0 / num_steps   # t가 1→0으로 감소

        for i in range(num_steps):
            t = 1.0 - i / num_steps  # 현재 t (1.0 → 0.0)
            t_tensor = torch.full(
                (x.shape[0],), t,
                device=x.device, dtype=x.dtype
            )
            with torch.no_grad():
                v_pred = model(x, t_tensor, context)

            x = self.euler_step(x, v_pred, t, dt)

        return x  # 최종 x₀ (깨끗한 데이터)


def logit_normal_sample_t(batch_size: int, device: torch.device,
                           mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    """
    Flow Matching 학습 시 권장 t 샘플링 분포.
    
    단순 Uniform[0,1] 대신 logit-normal 사용:
    - 중간 t 값(t≈0.5)에 더 집중
    - 너무 작거나 너무 큰 t 값의 trivial한 예측 회피
    
    u ~ N(mean, std) → t = sigmoid(u) = 1/(1+e^{-u})
    """
    u = torch.randn(batch_size, device=device) * std + mean
    t = torch.sigmoid(u)
    return t


def train_step_flow_matching(batch, vae, clip, model, scheduler, optimizer, scaler):
    """
    Flow Matching 학습 스텝.
    DDPM 학습과 거의 동일하지만 scheduler와 t 샘플링이 다름.
    """
    images, token_ids = batch
    batch_size = images.shape[0]
    device = images.device

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            latents = vae.encode(images).latent_dist.sample() * 0.18215
            text_emb = clip(token_ids).last_hidden_state

    # ── t를 [0, 1]에서 샘플링 (logit-normal 권장) ───────────────────
    t = logit_normal_sample_t(batch_size, device)  # (B,) ∈ [0, 1]

    noise = torch.randn_like(latents)

    # x_t = (1-t)*x₀ + t*ε
    x_t = scheduler.add_noise(latents, noise, t)

    # 목표 속도: v = ε - x₀
    v_target = scheduler.get_velocity_target(latents, noise, t)

    optimizer.zero_grad()
    with torch.cuda.amp.autocast():
        v_pred = model(x_t, t, text_emb)
        loss = F.mse_loss(v_pred, v_target)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    return loss


class RectifiedFlowSampler:
    """
    Flux/SD3 스타일의 고급 샘플러.
    
    Euler 외에 더 정확한 Heun's method (2차 Runge-Kutta) 사용 가능.
    """
    def __init__(self, scheduler: FlowMatchingScheduler):
        self.scheduler = scheduler

    @torch.no_grad()
    def sample_euler(self, model, noise, context, num_steps=20,
                     cfg_scale=7.0, neg_context=None):
        """
        Euler 샘플링 (기본, 빠름).
        Classifier-Free Guidance 지원.
        """
        x = noise
        dt = -1.0 / num_steps

        for i in range(num_steps):
            t = 1.0 - i / num_steps
            t_batch = torch.full((x.shape[0],), t, device=x.device)

            if cfg_scale > 1.0 and neg_context is not None:
                # CFG: 조건부/무조건부 예측
                x_input = torch.cat([x, x])
                t_input = torch.cat([t_batch, t_batch])
                ctx = torch.cat([context, neg_context])

                with torch.cuda.amp.autocast():
                    v_pred_both = model(x_input, t_input, ctx)
                v_cond, v_uncond = v_pred_both.chunk(2)
                v_pred = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                with torch.cuda.amp.autocast():
                    v_pred = model(x, t_batch, context)

            x = x + v_pred * dt

        return x

    @torch.no_grad()
    def sample_heun(self, model, noise, context, num_steps=10):
        """
        Heun's method (2차 정확도, 동일 스텝 수에서 더 정확).
        각 스텝에서 모델을 2번 호출 → Euler보다 느리지만 스텝 수를 줄일 수 있음.
        """
        x = noise
        dt = -1.0 / num_steps

        for i in range(num_steps):
            t = 1.0 - i / num_steps
            t_next = 1.0 - (i + 1) / num_steps
            t_batch = torch.full((x.shape[0],), t, device=x.device)
            t_next_batch = torch.full((x.shape[0],), t_next, device=x.device)

            # 1단계 (Euler 예측)
            with torch.cuda.amp.autocast():
                v1 = model(x, t_batch, context)
            x_next_euler = x + v1 * dt

            # 2단계 (보정)
            with torch.cuda.amp.autocast():
                v2 = model(x_next_euler, t_next_batch, context)

            # Heun 업데이트: 두 속도의 평균 사용
            x = x + 0.5 * (v1 + v2) * dt

        return x
```

---

## 4. 아키텍처 비교 표

| 항목 | SD 1.5 | SDXL | SD 3.0 | Flux.1 |
|------|--------|------|--------|--------|
| **출시** | 2022 | 2023 | 2024.3 | 2024.8 |
| **아키텍처** | U-Net | U-Net | MM-DiT | MM-DiT (개선) |
| **파라미터** | ~860M | ~2.6B | ~8B | ~12B |
| **학습 목표** | noise-pred (ε) | noise-pred (ε) | Flow Matching | Flow Matching |
| **텍스트 인코더** | CLIP ViT-L | CLIP ViT-L + OpenCLIP ViT-G | CLIP ViT-L + OpenCLIP ViT-G + T5-XXL | CLIP ViT-L + T5-XXL |
| **VAE 채널** | 4 | 4 | 16 | 16 |
| **기본 해상도** | 512px | 1024px | 1024px | 1024px |
| **권장 추론 스텝** | 20~50 | 20~50 | 20~28 | **4~8** |
| **타임스텝** | T=1000 (정수) | T=1000 (정수) | t∈[0,1] (연속) | t∈[0,1] (연속) |
| **Attention 방식** | Cross-Attention | Cross-Attention | Self+Cross (MM) | Self+Cross (MM) |
| **CFG 방식** | Standard | Standard | Standard | Guidance Distillation |

### 추론 스텝이 줄어든 이유

```
SD 1.5 (DDPM, 굴곡진 경로): 20~50 스텝 필요
  ε ~~~> (복잡한 곡선) ~~~> x₀

SDXL (DDPM 동일): 20~50 스텝
  ε ~~~> (복잡한 곡선) ~~~> x₀

SD 3.0 / Flux (Flow Matching, 직선 경로): 20~28 / 4~8 스텝
  ε ──→ (직선) ──→ x₀

Flux가 특히 적은 이유:
- Guidance Distillation (학습 시 CFG 결과를 증류)
- 더 정확한 직선 경로 학습
- Heun's method 등 고차 ODE solver 사용
```

### 모델 선택 가이드

| 목적 | 권장 모델 |
|------|---------|
| 학습/실험 (낮은 자원) | SD 1.5 |
| 고품질 이미지 (일반 GPU) | SDXL |
| 최신 품질 + 빠른 추론 | Flux.1 (schnell) |
| 파인튜닝 생태계 | SDXL (LoRA 자원 풍부) |
| 논문/연구 | SD 3.0 (오픈소스 가중치) |

---

## 요약

```
SD 1.5 → SDXL: 규모 확장, 이중 CLIP, micro-conditioning
SDXL  → SD 3.0: U-Net → MM-DiT, DDPM → Flow Matching, 16ch VAE
SD 3.0 → Flux: 더 큰 모델, guidance distillation, 4~8 스텝 추론
```

핵심 트렌드:
1. **아키텍처**: U-Net → Transformer (더 확장 가능, scaling law 적용)
2. **학습 목표**: noise prediction → v-prediction → flow matching (더 단순, 직선 경로)
3. **텍스트 조건**: CLIP → T5 (더 긴 프롬프트, 더 세밀한 제어)
4. **해상도**: 512px → 1024px+ (16채널 VAE로 메모리 효율)

이전 튜토리얼: [10. Fine-tuning (LoRA, DreamBooth, ControlNet)](10_finetuning.md)
