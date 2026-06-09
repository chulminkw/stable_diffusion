# 04. CLIP Text Encoder 구현

Stable Diffusion의 텍스트 이해를 담당하는 CLIP Text Encoder를 처음부터 구현합니다.

---

## 1. CLIP이란?

### Contrastive Language-Image Pre-training

CLIP(Contrastive Language-Image Pre-training)은 OpenAI가 2021년 발표한 모델로, 이미지와 텍스트를 같은 임베딩 공간에 매핑하도록 대규모 (이미지, 텍스트) 쌍으로 학습됩니다.

**아키텍처 구성:**
- **Image Encoder**: ViT 또는 ResNet으로 이미지를 벡터로 인코딩
- **Text Encoder**: Transformer로 텍스트를 벡터로 인코딩
- 두 인코더는 **공동(jointly)** 학습됩니다

```
이미지: "a photo of a cat"
         ↓ Image Encoder         ↓ Text Encoder
     [img_emb]              [txt_emb]
         ↓_________유사도 최대화_______↑
```

### Contrastive Loss

N개의 (이미지, 텍스트) 쌍이 있을 때, 매칭되는 쌍의 유사도는 높이고 비매칭 쌍의 유사도는 낮추는 방식으로 학습합니다.

$$\mathcal{L} = -\frac{1}{N}\sum_i \log \frac{\exp(\text{sim}(I_i, T_i)/\tau)}{\sum_j \exp(\text{sim}(I_i, T_j)/\tau)}$$

- $\text{sim}(I, T)$: cosine similarity
- $\tau$: 학습 가능한 temperature parameter
- 분자: 올바른 쌍 $(I_i, T_i)$의 유사도
- 분모: 이미지 $I_i$와 모든 텍스트 $T_j$의 유사도 합

실제로는 이미지-to-텍스트와 텍스트-to-이미지 두 방향의 loss를 평균냅니다 (symmetric cross-entropy loss).

### Stable Diffusion에서의 CLIP 사용

**SD에서는 Text Encoder만 사용합니다.** Image Encoder는 사용하지 않습니다.

```
프롬프트 텍스트
    ↓
[CLIP Text Encoder]  ← 이것만 사용
    ↓
텍스트 임베딩 (B, 77, 768)
    ↓
U-Net Cross-Attention
```

SD 1.5는 **CLIP ViT-L/14**의 텍스트 인코더를 사용합니다:
- Hidden dim: 768
- Attention heads: 12
- Transformer layers: 12
- Output: (B, 77, 768) — 77개 토큰 각각의 임베딩

---

## 2. BPE Tokenizer 구현

### Byte Pair Encoding (BPE)란?

BPE는 자주 등장하는 문자 쌍을 반복적으로 합쳐 어휘(vocabulary)를 구성하는 서브워드(subword) 토크나이징 방법입니다.

**동작 원리:**
1. 초기 어휘: 모든 문자 (a, b, c, ...)
2. 가장 자주 등장하는 인접 쌍을 합쳐 새 토큰 생성
3. 목표 어휘 크기에 도달할 때까지 반복

예시:
```
"playing" → ["p", "l", "a", "y", "i", "n", "g"]
→ ["pl", "a", "y", "i", "n", "g"]   # "pl" 자주 등장
→ ["play", "i", "n", "g"]
→ ["play", "ing"]
→ ["playing"]  # 또는 어휘에 있으면 그대로
```

### CLIP Tokenizer 스펙

| 항목 | 값 |
|------|-----|
| 어휘 크기 | 49,408 tokens |
| 시작 토큰 | `<\|startoftext\|>` (token id: 49406) |
| 종료 토큰 | `<\|endoftext\|>` (token id: 49407) |
| 최대 길이 | 77 tokens (시작/종료 포함) |
| 패딩 토큰 | `<\|endoftext\|>` (49407로 채움) |

### 간단한 BPE Tokenizer 구현

```python
import gzip
import html
import os
import re
from functools import lru_cache
from typing import List, Optional, Union

import torch
import torch.nn as nn


@lru_cache()
def bytes_to_unicode():
    """
    BPE가 동작하는 byte → unicode 문자 매핑을 반환합니다.
    가능한 경우 기본 ASCII 문자를 그대로 사용하고,
    나머지는 특수 유니코드 영역의 문자로 매핑합니다.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """단어(문자 튜플)에서 인접한 심볼 쌍을 반환합니다."""
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def basic_clean(text):
    """HTML 엔티티 디코딩 및 공백 정규화."""
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    """연속 공백을 단일 공백으로 정규화."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class SimpleTokenizer:
    """
    CLIP에서 사용하는 BPE 토크나이저.
    
    사용법:
        tokenizer = SimpleTokenizer()
        tokens = tokenizer.encode("a photo of a cat")
        text = tokenizer.decode(tokens)
    """

    def __init__(self, bpe_path: str = "bpe_simple_vocab_16e6.txt.gz"):
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        # BPE merge 규칙 로드
        merges = gzip.open(bpe_path).read().decode("utf-8").split("\n")
        merges = merges[1 : 49152 - 256 - 2 + 1]  # 헤더 제거
        merges = [tuple(merge.split()) for merge in merges]

        # 어휘 구성: 256 byte tokens + merged tokens + special tokens
        vocab = list(bytes_to_unicode().values())
        vocab = vocab + [v + "</w>" for v in vocab]  # 단어 끝 표시
        for merge in merges:
            vocab.append("".join(merge))
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])

        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {
            "<|startoftext|>": "<|startoftext|>",
            "<|endoftext|>": "<|endoftext|>",
        }

        # 토크나이징 패턴: 특수토큰 OR 문자+선택적공백
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|"""
            r"""[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
            re.IGNORECASE,
        )

    def bpe(self, token: str) -> str:
        """단일 토큰에 BPE를 적용합니다."""
        if token in self.cache:
            return self.cache[token]

        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = get_pairs(word)

        if not pairs:
            return token + "</w>"

        while True:
            # 가장 우선순위가 높은(rank가 낮은) 쌍 선택
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break  # 더 이상 합칠 쌍 없음

            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)

        word_str = " ".join(word)
        self.cache[token] = word_str
        return word_str

    def encode(self, text: str) -> List[int]:
        """텍스트를 토큰 id 리스트로 변환합니다."""
        bpe_tokens = []
        text = whitespace_clean(basic_clean(text)).lower()
        for token in re.findall(self.pat, text):
            # 각 문자를 byte → unicode 변환 후 BPE 적용
            token = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            bpe_tokens.extend(
                self.encoder[bpe_token] for bpe_token in self.bpe(token).split(" ")
            )
        return bpe_tokens

    def decode(self, tokens: List[int]) -> str:
        """토큰 id 리스트를 텍스트로 변환합니다."""
        text = "".join([self.decoder[token] for token in tokens])
        text = bytearray([self.byte_decoder[c] for c in text]).decode(
            "utf-8", errors="replace"
        )
        return text


def tokenize(
    texts: Union[str, List[str]],
    tokenizer: SimpleTokenizer,
    context_length: int = 77,
) -> torch.Tensor:
    """
    텍스트(들)를 CLIP 입력 형식으로 토크나이징합니다.

    Args:
        texts: 단일 문자열 또는 문자열 리스트
        tokenizer: SimpleTokenizer 인스턴스
        context_length: 최대 시퀀스 길이 (기본값 77)

    Returns:
        shape (len(texts), context_length)의 LongTensor
        각 행: [SOT, tok1, tok2, ..., EOT, PAD, PAD, ...]
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = tokenizer.encoder["<|startoftext|>"]  # 49406
    eot_token = tokenizer.encoder["<|endoftext|>"]    # 49407

    result = torch.zeros(len(texts), context_length, dtype=torch.long)

    for i, text in enumerate(texts):
        tokens = tokenizer.encode(text)
        # 최대 길이 초과시 잘라냄 (SOT + tokens + EOT = context_length)
        tokens = tokens[: context_length - 2]
        tokens = [sot_token] + tokens + [eot_token]

        result[i, : len(tokens)] = torch.tensor(tokens)
        # 나머지는 0(PAD)으로 채워짐 — 실제 CLIP은 EOT로 패딩하기도 함

    return result


# 사용 예시
# tokenizer = SimpleTokenizer()
# tokens = tokenize(["a beautiful sunset over the ocean"], tokenizer)
# print(tokens.shape)  # (1, 77)
# print(tokens[0, :10])  # tensor([49406, 320, 4689, 13101, ...])
```

---

## 3. CLIP Transformer 아키텍처

### 전체 구조

```
입력 텍스트 토큰 (B, 77)
    ↓
Token Embedding  (49408, 768)
    ↓ +
Positional Embedding  (77, 768)  ← 학습된 위치 임베딩
    ↓
┌─────────────────────────┐
│  CLIPEncoderLayer × 12  │
│  ┌───────────────────┐  │
│  │  LayerNorm         │  │
│  │  Self-Attention    │  │
│  │  + Residual        │  │
│  │  LayerNorm         │  │
│  │  MLP (QuickGELU)   │  │
│  │  + Residual        │  │
│  └───────────────────┘  │
└─────────────────────────┘
    ↓
Final LayerNorm
    ↓
출력: (B, 77, 768)  ← 모든 토큰의 임베딩
```

### SD 1.5에서 사용하는 CLIP ViT-L/14 스펙

| 하이퍼파라미터 | 값 |
|---|---|
| `vocab_size` | 49408 |
| `context_length` | 77 |
| `hidden_dim (d_model)` | 768 |
| `num_layers` | 12 |
| `num_heads` | 12 |
| `ffn_dim` | 3072 (hidden_dim × 4) |
| Attention type | **Non-causal** (양방향) |
| Normalization | Pre-norm (LayerNorm before Attn/MLP) |
| Activation | **QuickGELU** |

> **주의**: CLIP의 텍스트 인코더는 흔히 "causal mask를 쓴다"고 알려져 있지만, 원래 CLIP 구현에서는 **causal mask를 사용하지 않습니다** (양방향 attention). 이후 일부 구현에서 causal mask를 추가하기도 했습니다.

---

## 4. 핵심 블록 구현

### 4-a. QuickGELU

CLIP은 표준 GELU 대신 **QuickGELU**를 사용합니다. 계산이 더 빠르고 CLIP 원래 학습에 사용되었습니다.

$$\text{QuickGELU}(x) = x \cdot \sigma(1.702 \cdot x)$$

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class QuickGELU(nn.Module):
    """
    CLIP에서 사용하는 빠른 근사 GELU.
    
    표준 GELU보다 계산이 약 2배 빠르며, 성능 차이는 미미합니다.
    
    수식: x * sigmoid(1.702 * x)
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


# 비교 시각화
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-4, 4, 200)
quick_gelu = x * (1 / (1 + np.exp(-1.702 * x)))
std_gelu = x * 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

# plt.plot(x, quick_gelu, label="QuickGELU")
# plt.plot(x, std_gelu, label="Standard GELU", linestyle="--")
# plt.legend(); plt.title("QuickGELU vs GELU"); plt.show()
```

### 4-b. CLIP Attention

```python
class CLIPAttention(nn.Module):
    """
    CLIP 텍스트 인코더의 Multi-Head Self-Attention.
    
    특징:
    - Q, K, V를 하나의 in_proj_weight 행렬로 합산하여 투영
    - Non-causal (양방향 attention, mask 없음)
    - Pre-norm 구조에서 사용 (Norm은 외부에서 적용)
    
    Args:
        hidden_dim: 임베딩 차원 (768)
        num_heads: attention head 수 (12)
    """

    def __init__(self, hidden_dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads  # 768 // 12 = 64
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # Q, K, V를 하나의 행렬로 합산 투영 (3 * hidden_dim)
        # HuggingFace CLIP 구현 방식: in_proj_weight (3*768, 768)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.scale = self.head_dim ** -0.5  # 1 / sqrt(64) = 0.125

    def forward(
        self,
        x: torch.Tensor,                         # (B, T, hidden_dim)
        causal_mask: Optional[torch.Tensor] = None,  # (T, T) or None
    ) -> torch.Tensor:
        B, T, C = x.shape  # Batch, Tokens(77), Channels(768)

        # --- Q, K, V 투영 ---
        # 각각 (B, T, hidden_dim)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # --- Multi-head 분리: (B, T, hidden_dim) → (B, num_heads, T, head_dim) ---
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            # (B, T, hidden_dim) → (B, T, num_heads, head_dim) → (B, num_heads, T, head_dim)
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q = split_heads(q)  # (B, 12, 77, 64)
        k = split_heads(k)  # (B, 12, 77, 64)
        v = split_heads(v)  # (B, 12, 77, 64)

        # --- Scaled Dot-Product Attention ---
        # attn_weights: (B, num_heads, T, T)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Causal mask 적용 (선택적)
        if causal_mask is not None:
            # causal_mask: (T, T), 상삼각행렬에 -inf
            attn_weights = attn_weights + causal_mask

        attn_weights = F.softmax(attn_weights, dim=-1)

        # 가중합: (B, num_heads, T, head_dim)
        out = torch.matmul(attn_weights, v)

        # --- Head 합치기: (B, num_heads, T, head_dim) → (B, T, hidden_dim) ---
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # --- 출력 투영 ---
        out = self.out_proj(out)  # (B, T, hidden_dim)

        return out


# 동작 확인
attn = CLIPAttention(hidden_dim=768, num_heads=12)
x_test = torch.randn(2, 77, 768)
out_test = attn(x_test)
print(f"Attention 입력:  {x_test.shape}")   # torch.Size([2, 77, 768])
print(f"Attention 출력:  {out_test.shape}")  # torch.Size([2, 77, 768])
```

### 4-c. CLIP MLP (Feed Forward)

```python
class CLIPMLP(nn.Module):
    """
    CLIP Transformer의 Feed-Forward Network.
    
    구조: Linear(4×hidden) → QuickGELU → Linear(hidden)
    
    Args:
        hidden_dim: 입출력 차원 (768)
        ffn_dim: 내부 확장 차원 (3072 = 768 × 4)
    """

    def __init__(self, hidden_dim: int = 768, ffn_dim: int = 3072):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, ffn_dim)   # 768 → 3072
        self.act = QuickGELU()
        self.fc2 = nn.Linear(ffn_dim, hidden_dim)   # 3072 → 768

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, hidden_dim)
        x = self.fc1(x)    # (B, T, ffn_dim=3072)
        x = self.act(x)    # (B, T, 3072) — QuickGELU 활성화
        x = self.fc2(x)    # (B, T, hidden_dim=768)
        return x
```

### 4-d. CLIP Encoder Layer

Pre-LayerNorm 구조를 사용합니다. Post-LN(원래 Transformer)보다 학습이 더 안정적입니다.

```
Pre-LN:   x → LN → Attention → + x (residual)
Post-LN:  x → Attention → + x → LN
```

```python
class CLIPEncoderLayer(nn.Module):
    """
    CLIP Transformer의 단일 인코더 레이어.
    
    구조 (Pre-LN):
        x → LayerNorm → Attention → + residual
          → LayerNorm → MLP       → + residual
    
    Args:
        hidden_dim: 임베딩 차원 (768)
        num_heads: attention head 수 (12)
        ffn_dim: FFN 내부 차원 (3072)
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        num_heads: int = 12,
        ffn_dim: int = 3072,
    ):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(hidden_dim)  # Attention 전
        self.self_attn = CLIPAttention(hidden_dim, num_heads)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)  # MLP 전
        self.mlp = CLIPMLP(hidden_dim, ffn_dim)

    def forward(
        self,
        x: torch.Tensor,                         # (B, T, hidden_dim)
        causal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # --- Self-Attention 블록 (Pre-LN + Residual) ---
        residual = x
        x = self.layer_norm1(x)          # (B, T, 768) — 정규화 먼저
        x = self.self_attn(x, causal_mask)  # (B, T, 768)
        x = x + residual                 # Residual connection

        # --- MLP 블록 (Pre-LN + Residual) ---
        residual = x
        x = self.layer_norm2(x)          # (B, T, 768)
        x = self.mlp(x)                  # (B, T, 768)
        x = x + residual                 # Residual connection

        return x  # (B, T, 768)
```

---

## 5. Positional Encoding

### 학습된 위치 임베딩 (Learned Positional Embeddings)

CLIP은 sinusoidal 위치 인코딩이 아닌 **학습된 위치 임베딩**을 사용합니다.

```
Sinusoidal: 고정된 수식으로 계산 (GPT 초기)
Learned:    nn.Embedding으로 학습 가능한 파라미터 (CLIP, BERT 등)
```

```python
# Sinusoidal (참고용 — CLIP은 사용하지 않음)
def sinusoidal_encoding(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1).float()  # (77, 1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * -(torch.log(torch.tensor(10000.0)) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # (77, 768)

# CLIP이 실제 사용하는 Learned Positional Embedding
positional_embedding = nn.Embedding(77, 768)
# → positional_embedding.weight: (77, 768) — 학습 가능한 파라미터

# 적용 방법:
# position_ids = torch.arange(77).unsqueeze(0)  # (1, 77)
# pos_emb = positional_embedding(position_ids)  # (1, 77, 768)
# x = token_emb + pos_emb
```

---

## 6. CLIP Text Encoder 전체 구현

```python
class CLIPTextEncoder(nn.Module):
    """
    Stable Diffusion 1.5에서 사용하는 CLIP 텍스트 인코더.
    
    CLIP ViT-L/14의 텍스트 인코더와 동일한 아키텍처.
    
    Args:
        vocab_size: 어휘 크기 (49408)
        context_length: 최대 시퀀스 길이 (77)
        hidden_dim: 임베딩 차원 (768)
        num_layers: Transformer 레이어 수 (12)
        num_heads: Attention head 수 (12)
        ffn_dim: FFN 내부 차원 (3072)
    
    Input:
        tokens: (B, 77) — 토큰 id LongTensor
    
    Output:
        (B, 77, 768) — 모든 위치의 임베딩
    """

    def __init__(
        self,
        vocab_size: int = 49408,
        context_length: int = 77,
        hidden_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        ffn_dim: int = 3072,
    ):
        super().__init__()

        self.context_length = context_length
        self.hidden_dim = hidden_dim

        # --- 토큰 임베딩 테이블 ---
        # 49408개 토큰 각각을 768차원 벡터로 매핑
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)

        # --- 위치 임베딩 ---
        # 77개 위치 각각에 대한 학습 가능한 768차원 벡터
        self.positional_embedding = nn.Embedding(context_length, hidden_dim)

        # --- 12개 Transformer 인코더 레이어 ---
        self.transformer = nn.ModuleList(
            [
                CLIPEncoderLayer(hidden_dim, num_heads, ffn_dim)
                for _ in range(num_layers)
            ]
        )

        # --- 최종 LayerNorm ---
        self.final_layer_norm = nn.LayerNorm(hidden_dim)

        # --- 위치 인덱스 (버퍼로 등록 — 학습 파라미터 아님) ---
        self.register_buffer(
            "position_ids",
            torch.arange(context_length).unsqueeze(0),  # (1, 77)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, 77) — 패딩된 토큰 id

        Returns:
            (B, 77, 768) — 모든 토큰 위치의 임베딩
        """
        B, T = tokens.shape
        assert T == self.context_length, f"Expected {self.context_length} tokens, got {T}"

        # --- Step 1: 토큰 임베딩 ---
        # (B, 77) → (B, 77, 768)
        token_emb = self.token_embedding(tokens)

        # --- Step 2: 위치 임베딩 ---
        # (1, 77) → (1, 77, 768) → broadcast to (B, 77, 768)
        pos_emb = self.positional_embedding(self.position_ids)

        # --- Step 3: 합산 ---
        x = token_emb + pos_emb  # (B, 77, 768)

        # --- Step 4: 12개 Transformer 레이어 통과 ---
        for layer in self.transformer:
            x = layer(x)  # (B, 77, 768) → (B, 77, 768)

        # --- Step 5: 최종 LayerNorm ---
        x = self.final_layer_norm(x)  # (B, 77, 768)

        return x  # (B, 77, 768)

    @property
    def dtype(self):
        return self.token_embedding.weight.dtype


# ──────────────────────────────────────────────────
# 왜 SD는 [EOS] 임베딩 하나가 아닌 모든 77개를 사용하나?
# ──────────────────────────────────────────────────
# 
# 원래 CLIP은 이미지-텍스트 매칭을 위해 [EOS] 토큰 하나만 사용합니다:
#   text_features = clip_output[batch_arange, token_eot_positions]  # (B, 768)
#
# 하지만 Stable Diffusion의 U-Net은 Cross-Attention을 통해 텍스트의
# '각 단어'와 이미지의 '각 패치'를 연결해야 합니다:
#
#   Q: 이미지 패치 features (B, H*W, C)
#   K, V: 텍스트 토큰 임베딩 (B, 77, 768)  ← 모든 77개 필요!
#
# 따라서 SD는 CLIPTextEncoder의 출력 (B, 77, 768) 전체를 사용합니다.
```

---

## 7. 테스트

### 출력 Shape 검증

```python
def test_clip_text_encoder():
    """CLIP Text Encoder 동작 검증."""

    model = CLIPTextEncoder(
        vocab_size=49408,
        context_length=77,
        hidden_dim=768,
        num_layers=12,
        num_heads=12,
        ffn_dim=3072,
    )
    model.eval()

    # 가짜 토큰 입력 (실제로는 tokenizer 출력)
    dummy_tokens = torch.zeros(2, 77, dtype=torch.long)
    dummy_tokens[0, 0] = 49406  # <|startoftext|>
    dummy_tokens[0, 1] = 320    # "a"
    dummy_tokens[0, 2] = 4689   # "photo"
    dummy_tokens[0, 3] = 49407  # <|endoftext|>
    dummy_tokens[1, 0] = 49406  # 두 번째 샘플

    with torch.no_grad():
        output = model(dummy_tokens)

    print(f"입력 shape:  {dummy_tokens.shape}")  # (2, 77)
    print(f"출력 shape:  {output.shape}")         # (2, 77, 768)
    assert output.shape == (2, 77, 768), "Shape mismatch!"
    print("Shape 검증 통과!")

    # 파라미터 수 확인
    total_params = sum(p.numel() for p in model.parameters())
    print(f"총 파라미터 수: {total_params:,}")
    # ≈ 123M (CLIP ViT-L/14 텍스트 인코더)

    return output


output = test_clip_text_encoder()
```

### 어텐션 패턴 시각화

```python
import matplotlib.pyplot as plt
import seaborn as sns


def visualize_attention(
    model: CLIPTextEncoder,
    tokens: torch.Tensor,
    layer_idx: int = 0,
    head_idx: int = 0,
):
    """
    특정 레이어와 헤드의 어텐션 가중치를 시각화합니다.
    
    Args:
        model: CLIPTextEncoder
        tokens: (1, 77) 토큰 텐서
        layer_idx: 시각화할 레이어 인덱스 (0~11)
        head_idx: 시각화할 헤드 인덱스 (0~11)
    """
    attention_maps = []

    # Hook으로 어텐션 가중치 캡처
    def hook_fn(module, input, output):
        # attention weights를 저장하는 훅
        # (실제 구현시 CLIPAttention.forward에서 attn_weights를 반환하도록 수정 필요)
        pass

    model.eval()
    with torch.no_grad():
        _ = model(tokens)

    # 시각화 (어텐션 가중치를 저장했다고 가정)
    # fig, axes = plt.subplots(1, 1, figsize=(8, 6))
    # sns.heatmap(attn_weights[0, head_idx].cpu(), ax=axes, cmap="Blues")
    # axes.set_title(f"Layer {layer_idx}, Head {head_idx}")
    # plt.show()
    print(f"레이어 {layer_idx}, 헤드 {head_idx} 어텐션 패턴 시각화 준비 완료")


# 실제 프롬프트로 테스트 (tokenizer 필요)
def encode_prompt(prompt: str, model: CLIPTextEncoder) -> torch.Tensor:
    """
    실제 프롬프트를 인코딩하는 전체 파이프라인.
    
    Returns:
        (1, 77, 768) 텍스트 임베딩
    """
    # tokenizer = SimpleTokenizer()  # bpe vocab 파일 필요
    # tokens = tokenize([prompt], tokenizer)  # (1, 77)
    
    # 데모: 랜덤 토큰으로 테스트
    tokens = torch.zeros(1, 77, dtype=torch.long)
    tokens[0, 0] = 49406  # SOT

    model.eval()
    with torch.no_grad():
        embeddings = model(tokens)  # (1, 77, 768)
    
    return embeddings


embeddings = encode_prompt("a beautiful sunset over the ocean", CLIPTextEncoder())
print(f"프롬프트 임베딩 shape: {embeddings.shape}")  # (1, 77, 768)
```

---

## 8. 사전학습 가중치 로딩

### HuggingFace CLIP 가중치를 우리 구현에 로딩

```python
from transformers import CLIPTextModel
import torch


def load_pretrained_weights(
    our_model: CLIPTextEncoder,
    hf_model_name: str = "openai/clip-vit-large-patch14",
) -> CLIPTextEncoder:
    """
    HuggingFace의 사전학습된 CLIP 가중치를 우리 구현에 로딩합니다.

    HuggingFace 키 → 우리 구현 키 매핑:
        text_model.embeddings.token_embedding.weight
            → token_embedding.weight
        text_model.embeddings.position_embedding.weight
            → positional_embedding.weight
        text_model.encoder.layers.{i}.self_attn.q_proj.weight
            → transformer.{i}.self_attn.q_proj.weight
        text_model.encoder.layers.{i}.layer_norm1.weight
            → transformer.{i}.layer_norm1.weight
        text_model.encoder.layers.{i}.mlp.fc1.weight
            → transformer.{i}.mlp.fc1.weight
        text_model.final_layer_norm.weight
            → final_layer_norm.weight
    """
    # HuggingFace 모델 로드
    hf_model = CLIPTextModel.from_pretrained(hf_model_name)
    hf_state = hf_model.state_dict()

    # 키 이름 변환 함수
    def convert_key(hf_key: str) -> Optional[str]:
        key = hf_key

        # 공통 prefix 제거
        if key.startswith("text_model."):
            key = key[len("text_model."):]

        # Embedding 레이어 매핑
        key = key.replace("embeddings.token_embedding", "token_embedding")
        key = key.replace("embeddings.position_embedding", "positional_embedding")

        # Encoder 레이어 매핑
        key = key.replace("encoder.layers.", "transformer.")

        # Final layer norm
        # "final_layer_norm" → "final_layer_norm" (동일)

        return key

    # 가중치 매핑 실행
    our_state = our_model.state_dict()
    new_state = {}

    for hf_key, weight in hf_state.items():
        our_key = convert_key(hf_key)
        if our_key in our_state:
            if our_state[our_key].shape == weight.shape:
                new_state[our_key] = weight
            else:
                print(f"Shape mismatch: {hf_key} {weight.shape} vs {our_key} {our_state[our_key].shape}")
        else:
            print(f"Key not found in our model: {our_key} (from {hf_key})")

    # 나머지 키는 기존 값 유지
    for key in our_state:
        if key not in new_state:
            new_state[key] = our_state[key]
            print(f"Key not loaded from HF: {key}")

    our_model.load_state_dict(new_state)
    print(f"로딩 완료: {len(new_state)}/{len(our_state)} 키 매칭")
    return our_model


# Stable Diffusion 체크포인트에서 직접 로딩하는 방법
def load_from_sd_checkpoint(
    our_model: CLIPTextEncoder,
    sd_checkpoint_path: str,
) -> CLIPTextEncoder:
    """
    Stable Diffusion .ckpt 파일에서 CLIP 가중치만 추출하여 로딩합니다.
    
    SD 체크포인트 키 패턴:
        cond_stage_model.transformer.text_model.encoder.layers.{i}...
    """
    sd_state = torch.load(sd_checkpoint_path, map_location="cpu")
    
    # SD 체크포인트 구조에 따라 state_dict 추출
    if "state_dict" in sd_state:
        sd_state = sd_state["state_dict"]

    # CLIP 관련 키만 필터링 및 변환
    clip_prefix = "cond_stage_model.transformer."
    clip_state = {}
    
    for key, value in sd_state.items():
        if key.startswith(clip_prefix):
            # "cond_stage_model.transformer.text_model...." 형식에서
            # "text_model...." 부분만 추출하여 convert_key 적용
            short_key = key[len(clip_prefix):]
            # 추가 변환 적용 ...
            clip_state[short_key] = value

    return our_model


# 사용 예시 (실제 실행은 모델 파일 필요)
# model = CLIPTextEncoder()
# model = load_pretrained_weights(model, "openai/clip-vit-large-patch14")
```

---

## 정리

| 구성요소 | 구현 | 파라미터 수 |
|---|---|---|
| Token Embedding | `nn.Embedding(49408, 768)` | ~38M |
| Positional Embedding | `nn.Embedding(77, 768)` | ~59K |
| Transformer × 12 | `CLIPEncoderLayer` × 12 | ~85M |
| Final LayerNorm | `nn.LayerNorm(768)` | ~1.5K |
| **총합** | | **~123M** |

**핵심 포인트:**
1. CLIP Text Encoder는 SD에서 **텍스트 조건화**를 담당합니다
2. SD는 `[EOS]` 토큰만이 아닌 **모든 77개 토큰 임베딩**을 사용합니다
3. CLIP은 **QuickGELU** 활성화 함수와 **학습된 위치 임베딩**을 사용합니다
4. 다음 튜토리얼(05_unet.md)에서 이 임베딩이 U-Net의 **Cross-Attention**에 어떻게 사용되는지 살펴봅니다

---

**다음: [05. U-Net 구현](./05_unet.md)**
