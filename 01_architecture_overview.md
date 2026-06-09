# 01. Architecture Overview — The Big Picture Before You Code

> **Goal:** By the end of this section you should be able to draw the entire Stable Diffusion pipeline from memory, know the shape of every tensor at every stage, and have a clear mental model of *which* module does *what* — before writing a single implementation file.

---

## Table of Contents

1. [Stable Diffusion = Three Models Working Together](#1-stable-diffusion--three-models-working-together)
2. [Why Latent Space? The Core Idea of LDM](#2-why-latent-space-the-core-idea-of-ldm)
3. [Full Inference Flow — Code First](#3-full-inference-flow--code-first)
4. [Module Catalog](#4-module-catalog)
5. [Dependency Graph and Implementation Order](#5-dependency-graph-and-implementation-order)
6. [Tensor Shape Cheat Sheet](#6-tensor-shape-cheat-sheet)
7. [SD 1.5 vs SDXL vs SD3 Comparison](#7-sd-15-vs-sdxl-vs-sd3-comparison)

---

## 1. Stable Diffusion = Three Models Working Together

Stable Diffusion is not one neural network — it is **three separately trained models** composed at inference time:

```
                    ┌──────────────────────────────────────────────────────┐
  "a cat on         │               STABLE DIFFUSION PIPELINE              │
   a surfboard"     │                                                      │
       │            │  ┌─────────────────┐                                │
       │            │  │  CLIP TEXT      │  text tokens (B,77)            │
       └───────────►│  │  ENCODER        │ ─────────────────────────────► │ text_emb
                    │  │  (transformer)  │  (B, 77, 768)                  │     │
                    │  └─────────────────┘                                │     │
                    │                                                      │     ▼
  random noise      │  ┌─────────────────────────────────────────────┐   │  ┌──────┐
  z_T ~ N(0,I) ────►│  │              U-NET                          │◄──┘  │cross │
  (B,4,64,64)       │  │  (noise predictor, denoising backbone)      │      │attn  │
                    │  │                                             │      └──────┘
                    │  │   ResBlock ─► SpatialTransformer ─► ...    │
                    │  │       ▲                                     │
                    │  │  timestep t                                 │
                    │  └─────────────────┬───────────────────────────┘
                    │                    │ predicted noise ε  (B,4,64,64)
                    │                    │ (repeat T steps via scheduler)
                    │                    ▼
                    │  ┌─────────────────────────────────┐
                    │  │  VAE DECODER                    │  (B,4,64,64) → (B,3,512,512)
                    │  │  (upsamples latent → pixels)    │
                    │  └─────────────────────────────────┘
                    │                    │
                    └────────────────────┼──────────────────────────────────┘
                                         ▼
                                  final image (B,3,512,512)
```

### The Three Models at a Glance

| Model | What it does | Key input | Key output |
|---|---|---|---|
| **CLIP Text Encoder** | Converts text prompt into semantic vectors that the U-Net can condition on | Token IDs `(B, 77)` | Text embeddings `(B, 77, 768)` |
| **U-Net** | At each denoising step, predicts the noise that was added to the latent | Noisy latent + timestep + text emb | Predicted noise `(B, 4, 64, 64)` |
| **VAE** | Encoder compresses images to latent space at training time; Decoder expands latents back to pixels at inference | Image `(B, 3, 512, 512)` | Latent `(B, 4, 64, 64)` (and back) |

---

## 2. Why Latent Space? The Core Idea of LDM

### Pixel Space vs Latent Space Diffusion

**Original DDPM (2020)** runs diffusion directly in pixel space: noisy images live at full resolution `(B, 3, 512, 512)`.

**Latent Diffusion Model (LDM / Stable Diffusion, 2022)** compresses images first, then runs diffusion in the compressed latent space.

### The Computational Savings

```
Pixel space:   (B, 3, 512, 512)   →   3 × 512 × 512   =   786,432 values
Latent space:  (B, 4,  64,  64)   →   4 ×  64 ×  64   =    16,384 values

Compression ratio: 786,432 / 16,384 ≈ 48×
```

The U-Net (the expensive part — run hundreds of times during denoising) processes ~48× fewer elements. This is what makes SD fast enough to run on a consumer GPU.

### The 8× Spatial Downsampling

The VAE encoder uses 4 downsampling stages (each halves H and W):

```
(B, 3, 512, 512)
    ↓  stride-2 conv  (×4 stages)
(B, 4,  64,  64)       spatial factor = 512 / 64 = 8×
```

The extra 4 channels (3→4) are in the latent space by design — they can represent more information per spatial location than raw RGB, because the VAE learns a more efficient representation.

### VAE as a Perceptual Compressor

The VAE is not just an autoencoder. It is trained with:
1. **Reconstruction loss** (MSE + perceptual/LPIPS) — stay true to pixel content
2. **KL regularization** — latent distribution stays near $\mathcal{N}(0,I)$
3. **Adversarial (GAN) loss** — decoder outputs look sharp and photorealistic

The result: the latent space is smooth (good for diffusion), semantically meaningful (small moves in latent = small moves in image), and compact (48× fewer computations).

```
            VAE ENCODER                          VAE DECODER
            (at training time or                 (at inference time)
             img2img inference)

(B,3,512,512) ──► [Down×4] ──► (B,8,64,64) ──► sample ──► (B,4,64,64)
                                   ▲                              │
                               (mean, var)                        │
                               KL regularization          [Up×4] ▼
                                                      (B,3,512,512) = output image
```

Note: The encoder outputs `(B, 8, 64, 64)` (mean + log-var, 4 channels each). We sample to get `(B, 4, 64, 64)` latents. At inference, the VAE decoder only runs once at the very end.

---

## 3. Full Inference Flow — Code First

Before implementing any module, read through this complete pseudo-pipeline to understand **what calls what, in what order, with what shapes**.

```python
import torch

# ─────────────────────────────────────────────────────────────────────────────
# STABLE DIFFUSION INFERENCE — ANNOTATED PSEUDO-CODE
# All shapes use: B=1, SD 1.5 defaults
# ─────────────────────────────────────────────────────────────────────────────

def stable_diffusion_inference(
    prompt: str,
    negative_prompt: str = "",
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    seed: int = 42,
):
    device = "cuda"

    # ── STEP 1: Text Encoding (CLIP) ──────────────────────────────────────────
    # Tokenize both the positive prompt and the negative (empty) prompt.
    # We need BOTH for Classifier-Free Guidance (CFG).

    tokens_cond   = clip_tokenizer(prompt)            # shape: (1, 77)   int64
    tokens_uncond = clip_tokenizer(negative_prompt)   # shape: (1, 77)   int64

    # Stack into one batch so we run the encoder once
    tokens = torch.cat([tokens_uncond, tokens_cond], dim=0)  # (2, 77)

    text_emb = clip_text_encoder(tokens)              # (2, 77, 768)
    #   text_emb[0] = unconditional embedding (negative prompt)
    #   text_emb[1] = conditional embedding   (positive prompt)

    # ── STEP 2: Initialize Latent Noise ──────────────────────────────────────
    torch.manual_seed(seed)
    latent = torch.randn(1, 4, 64, 64, device=device)  # (1, 4, 64, 64)
    #   This is z_T — pure Gaussian noise in latent space.

    # Scale by the scheduler's initial sigma (important for DDIM/PNDM)
    latent = latent * scheduler.init_noise_sigma        # (1, 4, 64, 64)  float32

    # ── STEP 3: Reverse Diffusion Loop ────────────────────────────────────────
    # The scheduler determines WHICH timesteps to visit (e.g., 50 steps out of 1000)
    scheduler.set_timesteps(num_steps)                  # sets scheduler.timesteps

    for t in scheduler.timesteps:
        # t is a scalar timestep index, e.g., 980, 960, ..., 20, 0

        # Duplicate latent for CFG: one for uncond, one for cond
        latent_input = torch.cat([latent, latent], dim=0)  # (2, 4, 64, 64)

        # Scale input by scheduler (some schedulers rescale at each step)
        latent_input = scheduler.scale_model_input(latent_input, t)

        # ── U-Net forward pass ──
        # Predicts the noise that was added to latent_input at timestep t,
        # conditioned on text_emb.
        t_batch = torch.tensor([t, t], device=device)      # (2,)  int64
        noise_pred = unet(latent_input, t_batch, text_emb) # (2, 4, 64, 64)

        # ── Classifier-Free Guidance (CFG) ──
        # noise_pred[0] = uncond prediction
        # noise_pred[1] = cond   prediction
        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)

        # CFG formula: steer toward conditional, away from unconditional
        noise_pred = noise_pred_uncond + guidance_scale * (
            noise_pred_cond - noise_pred_uncond
        )
        # noise_pred: (1, 4, 64, 64)

        # ── Scheduler step: update the latent ──
        # This is the core denoising step (e.g., DDIM update rule)
        latent = scheduler.step(noise_pred, t, latent).prev_sample
        # latent: (1, 4, 64, 64)

    # After T steps, latent ≈ z_0 (the "clean" latent)

    # ── STEP 4: VAE Decode ────────────────────────────────────────────────────
    # Scale latent back from diffusion space to VAE space
    latent = latent / vae.scaling_factor                # (1, 4, 64, 64)

    # Decode: latent space → pixel space
    image = vae.decode(latent)                          # (1, 3, 512, 512)  in [-1, 1]

    # ── STEP 5: Post-process ──────────────────────────────────────────────────
    image = (image / 2 + 0.5).clamp(0, 1)              # (1, 3, 512, 512)  in [0, 1]
    image = (image * 255).to(torch.uint8)               # (1, 3, 512, 512)  uint8

    return image
```

### Classifier-Free Guidance (CFG) Intuition

CFG is the key technique that makes text conditioning strong:

```
noise_pred = uncond_pred + scale * (cond_pred - uncond_pred)

When scale=1.0:  noise_pred = cond_pred           (pure conditional)
When scale=7.5:  extrapolate BEYOND the conditional in the direction of (cond - uncond)
When scale=0.0:  noise_pred = uncond_pred          (ignore text entirely)
```

Higher guidance scale = image more closely matches the text, but less diverse/natural.

---

## 4. Module Catalog

Every class you will implement, with its contract:

| Module | Role | Input Shape(s) | Output Shape |
|---|---|---|---|
| **CLIPTokenizer** | Converts raw text string into integer token IDs | `str` | `(B, 77)` int64 |
| **CLIPTextEncoder** | Maps token IDs to contextual embeddings via transformer | `(B, 77)` int64 | `(B, 77, 768)` float32 |
| **TimestepEmbedding** | Sinusoidal + MLP embedding for the denoising timestep | `(B,)` int64 | `(B, 1280)` float32 |
| **ResBlock** | Conv residual block conditioned on timestep | `(B,C,H,W)` + `(B,1280)` | `(B,C',H,W)` |
| **SpatialTransformer** | Self-attn + cross-attn transformer block on spatial features | `(B,C,H,W)` + `(B,77,768)` | `(B,C,H,W)` |
| **UNetEncoder** | Downsampling path of U-Net (4 resolution levels) | `(B,4,64,64)` + time + text | List of skip tensors |
| **UNetMiddle** | Bottleneck: ResBlock + SpatialTransformer + ResBlock | Skip tensor + time + text | `(B,1280,8,8)` |
| **UNetDecoder** | Upsampling path of U-Net, uses skip connections | Skips + time + text | `(B,320,64,64)` |
| **UNet** | Full noise predictor; wraps encoder + middle + decoder | `(B,4,64,64)` + `(B,)` + `(B,77,768)` | `(B,4,64,64)` |
| **VAEEncoder** | Compresses image to latent (used at training / img2img) | `(B,3,512,512)` | `(B,8,64,64)` (mean+logvar) |
| **VAEDecoder** | Expands latent to image pixels | `(B,4,64,64)` | `(B,3,512,512)` |
| **DDIMScheduler** | Manages noise levels, timestep scheduling, denoising update | noise_pred + t + latent | denoised latent |
| **StableDiffusionPipeline** | Glues all modules together; runs inference | prompt `str` | image `(H,W,3)` uint8 |

---

## 5. Dependency Graph and Implementation Order

### ASCII Dependency Graph

```
                     ┌──────────────┐
                     │  Tokenizer   │  (no deps — pure string processing)
                     └──────┬───────┘
                            │ tokens (B,77)
                     ┌──────▼───────┐
                     │  CLIP Text   │  deps: MultiHeadAttention, LayerNorm
                     │  Encoder     │
                     └──────┬───────┘
                            │ text_emb (B,77,768)
                            │
     ┌──────────────────────┼────────────────────────────┐
     │                      │                            │
┌────▼─────┐         ┌──────▼──────────────────────────┐│
│ DDIM     │         │            U-Net                 ││
│ Scheduler│         │                                  ││
│          │         │  TimestepEmbedding               ││
│ (no NN   │         │       │                          ││
│  params) │         │  ResBlock ◄── GroupNorm          ││
└────┬─────┘         │       │      SiLU, Conv2d        ││
     │               │  SpatialTransformer              ││
     │               │       │                          ││
     │               │  MultiHeadAttention (self+cross) ││
     │               │       │                          ││
     │               │  UNet (encoder+middle+decoder)   ││
     │               └──────┬───────────────────────────┘│
     │                      │ noise_pred (B,4,64,64)      │
     │               ┌──────▼──────────────────────────┐ │
     └──────────────►│   Scheduler.step()              │ │
                     │   (update latent)               │ │
                     └──────┬──────────────────────────┘ │
                            │ denoised latent (B,4,64,64) │
                     ┌──────▼──────────────────────────┐  │
                     │   VAE Decoder                   │  │
                     │   (latent → pixel image)        │  │
                     └──────┬──────────────────────────┘  │
                            │                             │
                            ▼                             │
                       Final Image ◄───────────────────────┘
```

### Recommended Implementation Order

Implement modules in this sequence so you can **test each piece in isolation** before combining:

```
Step 1: CLIPTokenizer
        └── Pure Python / vocab file loading. No PyTorch.
            Test: tokenize("a photo of a cat") → known token IDs

Step 2: CLIPTextEncoder
        └── Transformer with MultiHeadAttention + LayerNorm + MLP
            Test: load OpenAI weights, compare embeddings vs reference

Step 3: DDIMScheduler
        └── Pure math, no trainable parameters
            Test: add noise at step T, then run T reverse steps → recover original

Step 4: U-Net building blocks
        ├── TimestepEmbedding  → test: same t gives same embedding
        ├── ResBlock           → test: shapes in/out, gradient flows through skip
        └── SpatialTransformer → test: self-attn and cross-attn shapes correct

Step 5: Full U-Net
        └── Assemble encoder + middle + decoder
            Test: forward pass with random inputs gives correct output shape

Step 6: VAE (Encoder + Decoder)
        └── Encoder: image → (mean, logvar)
            Decoder: latent → image
            Test: encode then decode an image; PSNR should be high (>30 dB)

Step 7: StableDiffusionPipeline
        └── Compose all modules into inference loop
            Test: generate image from a known prompt, compare to reference
```

**Why this order?**

- CLIP first: it has no dependency on diffusion math; you can load pretrained weights and verify against HuggingFace outputs immediately.
- Scheduler second: pure math, easy to unit-test, required for Step 7 but not earlier steps.
- U-Net blocks third: they are the most complex; building them incrementally (ResBlock → SpatialTransformer → full U-Net) keeps debugging tractable.
- VAE last among models: the encoder is only needed for training/img2img; the decoder is needed at the end of inference.
- Pipeline last: at this point every module is verified; integration is mostly wiring.

---

## 6. Tensor Shape Cheat Sheet

Use this as a reference while implementing. Every tensor that flows through the pipeline is listed here.

```python
# ─────────────────────────────────────────────────────────────────
# STABLE DIFFUSION 1.5 — TENSOR SHAPES AT EVERY STAGE
# B = batch size, typically 1 or 2 (doubled for CFG)
# ─────────────────────────────────────────────────────────────────

# ── Text Branch (CLIP) ────────────────────────────────────────────

prompt_str   = "a cat on a surfboard"          # raw string

tokens       : (B, 77)                         # after CLIP tokenizer
#   77 = max context length (padded/truncated)
#   values are integer token IDs in [0, 49408)

text_emb     : (B, 77, 768)                    # after CLIP text encoder
#   768 = CLIP ViT-L/14 hidden dim (SD 1.5)
#   77 contextual vectors, one per token position

# For CFG we always have B=2: [uncond_emb, cond_emb]
text_emb_cfg : (2, 77, 768)


# ── Image / Latent Branch ─────────────────────────────────────────

image        : (B, 3, 512, 512)                # original RGB image, values in [-1, 1]

# VAE Encoder output (mean and log-variance concatenated on channel dim)
enc_out      : (B, 8, 64, 64)                  # 8 = 4 channels mean + 4 channels logvar

latent_mean  : (B, 4, 64, 64)                  # enc_out[:, :4]
latent_logvar: (B, 4, 64, 64)                  # enc_out[:, 4:]

# Sampled latent (reparameterization trick)
latent       : (B, 4, 64, 64)                  # z = mean + eps * exp(0.5 * logvar)

# Scaled for the diffusion process (SD uses scaling_factor=0.18215)
latent_scaled: (B, 4, 64, 64)                  # latent * 0.18215

# After adding noise at timestep t
noisy_latent : (B, 4, 64, 64)                  # sqrt(alpha_bar_t)*latent + sqrt(1-alpha_bar_t)*eps


# ── Timestep Branch ──────────────────────────────────────────────

t            : (B,)                            # integer timestep indices, in [0, 999]

t_sinusoidal : (B, 320)                        # after sinusoidal embedding (half model_channels)
t_emb        : (B, 1280)                       # after two-layer MLP: 320 → 1280 → 1280
#   1280 = 4 * model_channels (model_channels=320 for SD 1.5)


# ── U-Net Internal Shapes ────────────────────────────────────────
# SD 1.5 channel schedule: [320, 640, 1280, 1280]
# Spatial resolution:      [64,   32,   16,    8]

# Encoder (downsampling path) — shapes at each level:
enc_level_0  : (B, 320,  64, 64)               # input convolved
enc_level_1  : (B, 640,  32, 32)               # after first downsample
enc_level_2  : (B, 1280, 16, 16)               # after second downsample
enc_level_3  : (B, 1280,  8,  8)               # after third downsample (bottleneck input)

# Middle block (bottleneck)
middle_out   : (B, 1280,  8,  8)               # ResBlock + SpatialTransformer + ResBlock

# Decoder (upsampling path) — skip connections are concatenated:
# After concat with skip: channels double, then conv reduces them back
dec_level_3  : (B, 1280, 16, 16)               # after upsample from bottleneck
dec_level_2  : (B, 640,  32, 32)               # after upsample
dec_level_1  : (B, 320,  64, 64)               # after upsample

# U-Net output
noise_pred   : (B, 4, 64, 64)                  # predicted noise epsilon


# ── SpatialTransformer Internal Shapes ──────────────────────────
# At level 0 (C=320, H=W=64):

spatial_in   : (B, 320, 64, 64)                # spatial feature map
spatial_flat : (B, 4096, 320)                  # (B, H*W, C) — flattened for transformer
#   4096 = 64 × 64

# After self-attention:
self_attn_out: (B, 4096, 320)                  # same shape

# Cross-attention Q comes from spatial, K/V from text:
#   Q: (B, 4096, 320)  (from spatial features)
#   K: (B, 77,   768)  (from text embeddings → projected to 320)
#   V: (B, 77,   768)  → projected to 320
cross_attn_out:(B, 4096, 320)

# Reshape back to spatial
spatial_out  : (B, 320, 64, 64)


# ── Final Decode ─────────────────────────────────────────────────

latent_final  : (B, 4, 64, 64)                 # z_0 after all denoising steps
latent_unscale: (B, 4, 64, 64)                 # / 0.18215 (undo scaling)
decoded_image : (B, 3, 512, 512)               # VAE decoder output, in [-1, 1]
output_image  : (B, 3, 512, 512)               # (decoded + 1) / 2, in [0, 1]
```

### Quick Reference Card

```
String ──CLIP tokenizer──► (B,77) ──CLIP encoder──► (B,77,768)
                                                         │
                                                     cross-attn
                                                         │
(B,4,64,64) ──t_emb(B,1280)──► U-Net ──────────────────► (B,4,64,64) noise_pred
     ▲                                                   │
     │                                                   │ scheduler step
     └───────────────── updated latent ◄─────────────────┘
                              │
                         VAE decode
                              │
                              ▼
                      (B,3,512,512) image
```

---

## 7. SD 1.5 vs SDXL vs SD3 Comparison

| Feature | SD 1.5 | SDXL 1.0 | SD3 / SD3.5 |
|---|---|---|---|
| **Release** | 2022 | 2023 | 2024 |
| **Native resolution** | 512×512 | 1024×1024 | 1024×1024 |
| **Latent channels** | 4 | 4 | 16 |
| **VAE downscale factor** | 8× | 8× | 8× |
| **U-Net architecture** | Standard U-Net | U-Net (larger) | DiT (Diffusion Transformer) |
| **Text encoder(s)** | CLIP ViT-L/14 (768-dim) | CLIP ViT-L/14 + OpenCLIP ViT-bigG (1280-dim) | CLIP ViT-L + OpenCLIP ViT-bigG + T5-XXL |
| **Text embedding dim** | 768 | 2048 (concat) | 4096 (T5) + 2048 (CLIP pooled) |
| **Context length** | 77 tokens | 77 tokens | 77 tokens (CLIP) + 256 tokens (T5) |
| **U-Net channels** | 320 (base) | 320/640/1280 | N/A (DiT) |
| **Transformer depth** | 32 (CLIP only) | 32 (CLIP), 26 (bigG) | 38 blocks (MMDiT) |
| **Conditioning mechanism** | Cross-attention | Cross-attention | Multimodal DiT (MMDiT) — text and image tokens processed jointly |
| **CFG** | Standard | Standard | Standard |
| **Approximate params** | ~860M (U-Net) | ~2.6B (U-Net) | ~8B (SD3.5 Large) |
| **Training objective** | $\epsilon$-prediction (noise) | $\epsilon$-prediction | Flow Matching (rectified flow) |
| **Scheduler** | PNDM / DDIM / DPM | DDIM / DPM++ | Euler (flow) |
| **Key improvement over prev.** | Baseline LDM | Better text fidelity, multi-aspect | Better text rendering, fewer artifacts |

### What This Course Implements

This course implements **SD 1.5** from scratch. It is the simplest version that contains all the core ideas:
- Latent diffusion in 4-channel latent space
- CLIP text conditioning via cross-attention
- U-Net with ResBlocks and SpatialTransformers
- DDIM sampling

Once you understand SD 1.5 at the code level, upgrading to SDXL (add a second text encoder, enlarge the U-Net) or SD3 (replace U-Net with DiT, switch to flow matching) is a well-defined incremental change rather than a mystery.

---

## Summary: The Mental Model

Before writing any code, internalize this chain:

```
[text prompt]
     │
     ▼
 CLIP encoder  →  77 semantic vectors  →  conditions U-Net via cross-attention
                                                        │
[random noise z_T]                                      │
     │                                                  │
     ▼                                                  ▼
 for t in T..1:                              U-Net predicts noise ε_t
     │                                                  │
     └──────── scheduler removes noise ◄────────────────┘
                         │
                    clean latent z_0
                         │
                         ▼
                   VAE decoder  →  512×512 image
```

Each arrow in this diagram is one module you will implement. Start with the prerequisites (`00_prerequisites.md`) if any of the math is unfamiliar, then proceed to implement modules in the order given in Section 5.

**Next:** `02_clip_text_encoder.md` — implementing the CLIP tokenizer and text transformer.
