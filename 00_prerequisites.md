# 00. Prerequisites — Math & Deep Learning Foundations

> **Target audience:** ML engineers comfortable with PyTorch who need a concise refresher on the mathematical building blocks that appear repeatedly throughout the Stable Diffusion implementation. Each section is self-contained; skip what you already know.

---

## Table of Contents

1. [KL Divergence](#1-kl-divergence)
2. [ELBO (Evidence Lower BOund)](#2-elbo-evidence-lower-bound)
3. [Bayes' Theorem](#3-bayes-theorem)
4. [Multi-Head Attention](#4-multi-head-attention-mechanism)
5. [Residual Block (ResBlock)](#5-residual-block-resblock)
6. [Group Normalization](#6-group-normalization)

---

## 1. KL Divergence

### What is it?

KL divergence (Kullback-Leibler divergence) measures how much one probability distribution $P$ differs from a reference distribution $Q$. For discrete distributions:

$$D_{KL}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)}$$

For continuous distributions:

$$D_{KL}(P \| Q) = \int_{-\infty}^{\infty} p(x) \log \frac{p(x)}{q(x)} \, dx$$

### Intuition

Think of $Q$ as your "prior belief" about the world, and $P$ as the "true distribution" you observed. KL divergence answers: **how many extra bits of information do you waste on average if you use $Q$ to encode data that actually comes from $P$?**

- $D_{KL}(P \| Q) = 0$ means $P$ and $Q$ are identical.
- $D_{KL}(P \| Q) \to \infty$ means $Q$ assigns probability zero to regions where $P$ has mass — a catastrophic mismatch.

### Why KL is Asymmetric

$$D_{KL}(P \| Q) \neq D_{KL}(Q \| P)$$

This is **not** a distance metric. The two directions have different behavior:

| Direction | Name | Behavior |
|---|---|---|
| $D_{KL}(P \| Q)$ | Forward KL / "mean-seeking" | $Q$ must cover all modes of $P$; zero-avoiding |
| $D_{KL}(Q \| P)$ | Reverse KL / "mode-seeking" | $Q$ can collapse onto one mode of $P$; zero-forcing |

In VAEs we minimize $D_{KL}(q(z|x) \| p(z))$ — the **reverse** direction — which encourages the approximate posterior $q$ to stay close to the prior $p(z)$.

### KL Between Two Gaussians — Closed Form

Let $P = \mathcal{N}(\mu_1, \sigma_1^2)$ and $Q = \mathcal{N}(\mu_2, \sigma_2^2)$. The closed-form KL is:

$$D_{KL}(P \| Q) = \log \frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$

In a VAE the prior is the standard normal $p(z) = \mathcal{N}(0, I)$, so set $\mu_2 = 0, \sigma_2 = 1$:

$$D_{KL}(\mathcal{N}(\mu, \sigma^2) \| \mathcal{N}(0,1)) = -\frac{1}{2} \sum_{j=1}^{d} \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

### PyTorch Implementation

```python
import torch
import torch.nn.functional as F


def kl_gaussian(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """
    KL divergence between N(mu, exp(log_var)) and N(0, 1).

    Uses the closed-form:
        KL = -0.5 * sum(1 + log_var - mu^2 - exp(log_var))

    Args:
        mu:      (B, D)  mean of the approximate posterior
        log_var: (B, D)  log-variance of the approximate posterior

    Returns:
        kl: (B,) per-sample KL divergence (sum over latent dims)
    """
    # Each term is per latent dimension; sum over D, keep batch dimension
    kl_per_dim = -0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp())
    return kl_per_dim.sum(dim=-1)   # shape: (B,)


def kl_gaussian_general(
    mu1: torch.Tensor, log_var1: torch.Tensor,
    mu2: torch.Tensor, log_var2: torch.Tensor,
) -> torch.Tensor:
    """
    KL divergence between N(mu1, var1) and N(mu2, var2).
    General two-Gaussian closed form.
    """
    var1 = log_var1.exp()
    var2 = log_var2.exp()
    kl = (
        0.5 * (
            log_var2 - log_var1
            + (var1 + (mu1 - mu2).pow(2)) / var2
            - 1.0
        )
    )
    return kl.sum(dim=-1)


# --- Quick sanity check ---
if __name__ == "__main__":
    B, D = 4, 16
    mu = torch.zeros(B, D)
    log_var = torch.zeros(B, D)   # sigma = 1, same as prior

    kl = kl_gaussian(mu, log_var)
    print(f"KL(N(0,1) || N(0,1)) = {kl.mean().item():.4f}")  # expected: 0.0

    mu2 = torch.ones(B, D)
    kl2 = kl_gaussian(mu2, log_var)
    print(f"KL(N(1,1) || N(0,1)) = {kl2.mean().item():.4f}")  # expected: D/2 = 8.0
```

**Expected output:**
```
KL(N(0,1) || N(0,1)) = 0.0000
KL(N(1,1) || N(0,1)) = 8.0000
```

---

## 2. ELBO (Evidence Lower BOund)

### The Problem: Intractable Log-Likelihood

Given a generative model $p_\theta(x) = \int p_\theta(x|z)\,p(z)\,dz$, we want to maximize the **log-likelihood** of observed data $x$:

$$\log p_\theta(x) = \log \int p_\theta(x|z)\,p(z)\,dz$$

This integral is **intractable** for high-dimensional $z$ (e.g., a 4×64×64 latent). We cannot enumerate all possible latents.

### ELBO Derivation

We introduce an **approximate posterior** $q_\phi(z|x)$ — a neural network (the encoder) that guesses which $z$ values likely produced $x$. We can write:

$$\log p_\theta(x) = \log \int p_\theta(x|z)\,p(z)\,dz$$

Multiply and divide by $q_\phi(z|x)$ inside the integral:

$$= \log \int q_\phi(z|x) \frac{p_\theta(x|z)\,p(z)}{q_\phi(z|x)}\,dz$$

By Jensen's inequality ($\log \mathbb{E}[f(z)] \geq \mathbb{E}[\log f(z)]$ for concave $\log$):

$$\geq \int q_\phi(z|x) \log \frac{p_\theta(x|z)\,p(z)}{q_\phi(z|x)}\,dz$$

$$= \underbrace{\mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right]}_{\text{reconstruction term}} - \underbrace{D_{KL}\!\left(q_\phi(z|x) \| p(z)\right)}_{\text{regularization term}}$$

This lower bound on $\log p_\theta(x)$ is called the **ELBO**:

$$\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(z|x)}\!\left[\log p_\theta(x|z)\right] - D_{KL}\!\left(q_\phi(z|x) \| p(z)\right)$$

### The Two Terms Explained

| Term | Name | Role |
|---|---|---|
| $\mathbb{E}_{q}[\log p_\theta(x\|z)]$ | **Reconstruction loss** | Decoder should be able to reconstruct $x$ from the sampled $z$. In practice: MSE or BCE pixel loss. |
| $D_{KL}(q_\phi(z\|x) \| p(z))$ | **Regularization (KL penalty)** | Posterior should not stray too far from the prior $\mathcal{N}(0,I)$. Keeps the latent space well-structured. |

**Maximizing ELBO = Maximizing a lower bound on log-likelihood.** When the gap between ELBO and $\log p(x)$ is zero, $q_\phi(z|x) = p_\theta(z|x)$ (perfect posterior approximation).

### PyTorch ELBO Loss

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class VAELoss(nn.Module):
    """
    ELBO loss for a VAE.

    Loss = -ELBO = reconstruction_loss + beta * kl_loss

    beta=1  → standard VAE
    beta>1  → beta-VAE (stronger disentanglement pressure)
    """

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(
        self,
        x_reconstructed: torch.Tensor,  # (B, C, H, W) decoder output
        x_original: torch.Tensor,       # (B, C, H, W) input image
        mu: torch.Tensor,               # (B, D) encoder mean
        log_var: torch.Tensor,          # (B, D) encoder log-variance
    ) -> dict:

        B = x_original.size(0)

        # --- Reconstruction loss ---
        # MSE is a common choice; it corresponds to a Gaussian decoder p(x|z).
        # For images in [-1, 1] this is standard practice.
        recon_loss = F.mse_loss(x_reconstructed, x_original, reduction="sum") / B

        # --- KL divergence ---
        # Closed-form KL(N(mu, sigma^2) || N(0, I))
        kl_loss = -0.5 * (1.0 + log_var - mu.pow(2) - log_var.exp())
        kl_loss = kl_loss.sum(dim=-1).mean()   # average over batch

        # --- Total ELBO loss (negated because we minimize) ---
        total_loss = recon_loss + self.beta * kl_loss

        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
        }


# --- Toy example ---
if __name__ == "__main__":
    criterion = VAELoss(beta=1.0)

    B, C, H, W, D = 4, 3, 32, 32, 128
    x_orig  = torch.randn(B, C, H, W)
    x_recon = torch.randn(B, C, H, W)   # pretend decoder output
    mu      = torch.randn(B, D) * 0.1   # near-zero mean → low KL
    log_var = torch.zeros(B, D)          # log(1) = 0

    losses = criterion(x_recon, x_orig, mu, log_var)
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")
```

### Connection to Stable Diffusion

In Stable Diffusion's VAE, the ELBO is augmented with a **perceptual loss** and a **GAN discriminator loss** to produce sharp, high-frequency details that pure MSE reconstruction cannot capture. The KL term is weighted very small ($\beta \approx 10^{-6}$) to prioritize reconstruction quality over a tight prior.

---

## 3. Bayes' Theorem

### The Formula

$$p(z|x) = \frac{p(x|z)\,p(z)}{p(x)}$$

| Term | Name | Meaning in a generative model |
|---|---|---|
| $p(z\|x)$ | **Posterior** | Given an image $x$, what latents $z$ likely produced it? |
| $p(x\|z)$ | **Likelihood** | Given latent $z$, how probable is image $x$? (the decoder) |
| $p(z)$ | **Prior** | What distribution do we assume over latents? (usually $\mathcal{N}(0,I)$) |
| $p(x)$ | **Evidence / marginal likelihood** | Overall probability of image $x$ (intractable!) |

### Why the Posterior is Intractable

The evidence $p(x) = \int p(x|z)\,p(z)\,dz$ requires integrating over **all possible latents**, which is astronomically expensive in high dimensions.

Since $p(x)$ is intractable, the **posterior** $p(z|x)$ is also intractable — we cannot compute it directly.

**Solution:** Use a learned approximate posterior $q_\phi(z|x)$ (the VAE encoder) and minimize the gap between it and the true posterior. This gap is exactly what the ELBO measures.

```python
import torch
import torch.nn as nn


class BayesianIntuition(nn.Module):
    """
    Demonstrates the encoder/decoder as a Bayesian model.

    p(z)       = N(0, I)          ← prior
    p(x|z)     = Decoder(z)       ← likelihood (intractable marginal)
    q(z|x)     = Encoder(x)       ← approximate posterior
    """

    def __init__(self, img_dim: int = 784, latent_dim: int = 32):
        super().__init__()

        # Encoder: x -> (mu, log_var) — approximates posterior q(z|x)
        self.encoder = nn.Sequential(
            nn.Linear(img_dim, 256),
            nn.SiLU(),
        )
        self.fc_mu      = nn.Linear(256, latent_dim)
        self.fc_log_var = nn.Linear(256, latent_dim)

        # Decoder: z -> x_reconstructed — models likelihood p(x|z)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, img_dim),
        )

    def encode(self, x: torch.Tensor):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_log_var(h)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick: z = mu + eps * sigma, eps ~ N(0, I)
        Allows gradients to flow through the sampling step.
        """
        if self.training:
            std = (0.5 * log_var).exp()
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # deterministic at inference time

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decode(z)
        return x_recon, mu, log_var


# --- Sanity check ---
if __name__ == "__main__":
    model = BayesianIntuition(img_dim=784, latent_dim=32)
    x = torch.randn(8, 784)                    # batch of 8 flat images
    x_recon, mu, log_var = model(x)
    print(f"x shape:      {x.shape}")          # (8, 784)
    print(f"mu shape:     {mu.shape}")         # (8, 32)
    print(f"x_recon:      {x_recon.shape}")    # (8, 784)
```

---

## 4. Multi-Head Attention Mechanism

### Query, Key, Value — The Intuition

Think of attention as a **soft database lookup**:

- **Key (K):** Each entry in the database advertises itself with a key.
- **Query (Q):** You arrive with a query: "I'm looking for something like this."
- **Value (V):** The actual content stored at each database entry.

The attention mechanism computes how similar your query is to every key, converts those similarities to a probability distribution (softmax), then returns a weighted sum of values.

**Self-attention:** Q, K, V all come from the same sequence (e.g., spatial features attending to each other in the U-Net).

**Cross-attention:** Q comes from one modality (image features), K and V come from another (text embeddings). This is how text conditioning works in Stable Diffusion.

### Scaled Dot-Product Attention

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

- $Q \in \mathbb{R}^{n \times d_k}$, $K \in \mathbb{R}^{m \times d_k}$, $V \in \mathbb{R}^{m \times d_v}$
- $n$ = query length, $m$ = key/value length (same for self-attention), $d_k$ = key dimension
- The $\frac{1}{\sqrt{d_k}}$ scaling prevents the dot products from growing large in magnitude (which would push softmax into saturated, near-zero-gradient regions)

### Multi-Head Attention

Rather than computing one attention function, we run $h$ attention "heads" in parallel, each with its own learned projections:

$$\text{head}_i = \text{Attention}(QW_i^Q,\; KW_i^K,\; VW_i^V)$$

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)\,W^O$$

- $W_i^Q \in \mathbb{R}^{d_{model} \times d_k}$, $W_i^K \in \mathbb{R}^{d_{model} \times d_k}$, $W_i^V \in \mathbb{R}^{d_{model} \times d_v}$
- $W^O \in \mathbb{R}^{h \cdot d_v \times d_{model}}$
- Typically $d_k = d_v = d_{model} / h$

Each head can learn to attend to different aspects of the input (e.g., one head learns spatial proximity, another learns semantic similarity).

### Full PyTorch Implementation from Scratch

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention from scratch (no nn.MultiheadAttention).

    Supports both:
      - Self-attention:  query, key, value all from x         (context=None)
      - Cross-attention: query from x, key/value from context (context=x_ctx)

    Args:
        d_model:    model (embedding) dimension
        num_heads:  number of attention heads
        dropout:    attention weight dropout probability
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_k       = d_model // num_heads  # head dimension

        # Learned projections for Q, K, V, and output
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.scale   = math.sqrt(self.d_k)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape (B, seq_len, d_model) -> (B, num_heads, seq_len, d_k)
        """
        B, seq_len, _ = x.shape
        x = x.view(B, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)   # (B, num_heads, seq_len, d_k)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape (B, num_heads, seq_len, d_k) -> (B, seq_len, d_model)
        """
        B, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(B, seq_len, self.d_model)

    def scaled_dot_product_attention(
        self,
        Q: torch.Tensor,   # (B, heads, n, d_k)
        K: torch.Tensor,   # (B, heads, m, d_k)
        V: torch.Tensor,   # (B, heads, m, d_k)
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Attention scores: (B, heads, n, m)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            # mask=True means "ignore this position"
            scores = scores.masked_fill(mask, float("-inf"))

        # Attention weights: softmax over key dimension
        attn_weights = F.softmax(scores, dim=-1)         # (B, heads, n, m)
        attn_weights = self.dropout(attn_weights)

        # Weighted sum of values
        return torch.matmul(attn_weights, V)             # (B, heads, n, d_k)

    def forward(
        self,
        x: torch.Tensor,                    # (B, n, d_model)  — queries come from x
        context: torch.Tensor | None = None, # (B, m, d_model)  — keys/values source
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x:       query source        (B, n, d_model)
        context: key/value source    (B, m, d_model)
                 If None → self-attention (context = x)
        """
        if context is None:
            context = x   # self-attention

        # Project to Q, K, V
        Q = self.W_q(x)        # (B, n, d_model)
        K = self.W_k(context)  # (B, m, d_model)
        V = self.W_v(context)  # (B, m, d_model)

        # Split into multiple heads
        Q = self._split_heads(Q)   # (B, heads, n, d_k)
        K = self._split_heads(K)   # (B, heads, m, d_k)
        V = self._split_heads(V)   # (B, heads, m, d_k)

        # Scaled dot-product attention (per head)
        attn_out = self.scaled_dot_product_attention(Q, K, V, mask)
        # attn_out: (B, heads, n, d_k)

        # Merge heads back
        attn_out = self._merge_heads(attn_out)   # (B, n, d_model)

        # Final output projection
        return self.W_o(attn_out)                # (B, n, d_model)


# --- Sanity checks ---
if __name__ == "__main__":
    d_model, num_heads = 512, 8
    B, n, m = 2, 16, 77   # 16 spatial tokens attending to 77 text tokens

    attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

    # Self-attention
    x = torch.randn(B, n, d_model)
    out_self = attn(x)
    print(f"Self-attention output: {out_self.shape}")   # (2, 16, 512)

    # Cross-attention (image features -> text context)
    text_ctx = torch.randn(B, m, d_model)
    out_cross = attn(x, context=text_ctx)
    print(f"Cross-attention output: {out_cross.shape}") # (2, 16, 512)
```

### Cross-Attention vs Self-Attention in Stable Diffusion

```
Self-attention  (inside ResBlock / SpatialTransformer):
   x ──► [Q,K,V projections] ──► Attention(Q,K,V) ──► out
   Spatial tokens attend to each other → capture global structure

Cross-attention (inside SpatialTransformer):
   image_features ──► [Q projection]  ──┐
                                         ├──► Attention(Q,K,V) ──► out
   text_embeddings  ──► [K,V projections]┘
   Image tokens "read" the text description → text conditioning
```

---

## 5. Residual Block (ResBlock)

### The Vanishing Gradient Problem

In deep networks, gradients shrink exponentially as they are backpropagated through many non-linear layers. A 100-layer network without skip connections effectively stops learning in early layers.

### The Skip Connection Solution

He et al. (2016) proposed the residual connection:

$$y = F(x, \{W_i\}) + x$$

Instead of learning the full mapping $H(x)$, the block only needs to learn the **residual** $F(x) = H(x) - x$.

**Why this helps:**
- Gradient highway: $\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \cdot \left(\frac{\partial F}{\partial x} + 1\right)$
- The "+1" ensures the gradient has a direct path back through all layers
- If $F(x) = 0$ (the block contributes nothing), the output is just the identity: zero-cost layers

### Stable Diffusion's ResBlock

The ResBlock in Stable Diffusion uses **GroupNorm + SiLU + Conv2d** (not BatchNorm + ReLU as in the original ResNet). It also receives a **timestep embedding** to condition the block on the current noise level.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """
    Residual block used throughout Stable Diffusion's U-Net.

    Structure:
        x ──► GroupNorm ──► SiLU ──► Conv2d
              ──► (+ timestep_emb projection)
              ──► GroupNorm ──► SiLU ──► Dropout ──► Conv2d
              ──► (+ skip connection from x via 1x1 conv if channels change)

    Args:
        in_channels:    input channel count
        out_channels:   output channel count
        time_emb_dim:   dimension of the timestep embedding vector
        num_groups:     number of groups for GroupNorm (default 32)
        dropout:        dropout probability
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        num_groups: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()

        # --- First sub-block ---
        self.norm1 = nn.GroupNorm(num_groups, in_channels, eps=1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # --- Timestep embedding projection ---
        # Timestep emb shape: (B, time_emb_dim) -> (B, out_channels)
        self.time_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels),
        )

        # --- Second sub-block ---
        self.norm2   = nn.GroupNorm(num_groups, out_channels, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.conv2   = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # --- Skip connection ---
        # If channel dims differ we need a 1x1 conv to match them
        if in_channels != out_channels:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip_conv = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,         # (B, in_channels, H, W)
        time_emb: torch.Tensor,  # (B, time_emb_dim)
    ) -> torch.Tensor:           # (B, out_channels, H, W)

        # --- First path ---
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)                         # (B, out_channels, H, W)

        # --- Inject timestep embedding ---
        # Broadcast over spatial dims: (B, out_channels) -> (B, out_channels, 1, 1)
        t = self.time_proj(time_emb)[:, :, None, None]
        h = h + t                                 # (B, out_channels, H, W)

        # --- Second path ---
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)                         # (B, out_channels, H, W)

        # --- Residual skip ---
        return h + self.skip_conv(x)              # (B, out_channels, H, W)


# --- Sanity check ---
if __name__ == "__main__":
    B, C_in, C_out, H, W = 2, 128, 256, 32, 32
    time_emb_dim = 512

    block = ResBlock(C_in, C_out, time_emb_dim)
    x = torch.randn(B, C_in, H, W)
    t = torch.randn(B, time_emb_dim)

    out = block(x, t)
    print(f"Input:  {x.shape}")   # (2, 128, 32, 32)
    print(f"Output: {out.shape}") # (2, 256, 32, 32)
```

**Key design choices vs vanilla ResNet:**

| Feature | Original ResNet | SD U-Net ResBlock |
|---|---|---|
| Normalization | BatchNorm | GroupNorm |
| Activation | ReLU | SiLU (Swish) |
| Conditioning | None | Timestep embedding added after first conv |
| Architecture goal | Classification | Noise prediction |

---

## 6. Group Normalization

### Why BatchNorm Fails for Generative Models

BatchNorm normalizes across the **batch dimension**:

$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad \mu_B = \frac{1}{B}\sum_{i=1}^B x_i$$

Problems in the generative setting:
1. **Small batch sizes:** Stable Diffusion often trains with batch size 1–4 (images are large). BatchNorm statistics are unreliable with small $B$.
2. **Inference:** At inference, the running mean/var can be wildly wrong if the test distribution shifts.
3. **Autoregressive / RNN:** BatchNorm does not work for variable-length sequences.

### Group Normalization

GroupNorm (Wu & He, 2018) normalizes over **groups of channels** for each sample independently — no dependence on batch size:

$$\hat{x}_{b,c,h,w} = \frac{x_{b,c,h,w} - \mu_{b,g}}{\sqrt{\sigma_{b,g}^2 + \epsilon}}$$

where $g$ is the group index, and $\mu_{b,g}$, $\sigma_{b,g}$ are computed over the spatial dimensions AND the channels within group $g$, for sample $b$ alone.

```
Channels: [  0  1  2  3  4  5  6  7  8  9  10  11  12  13  14  15 ]
           |────── Group 0 ──────|────── Group 1 ──────|── Group 2... ──|
           (normalize each group independently per sample)
```

### Comparison

| Method | Normalize over | Works with B=1? | Stable Diffusion? |
|---|---|---|---|
| BatchNorm | Batch × spatial | No | No |
| LayerNorm | Channels × spatial | Yes | Used in transformers |
| InstanceNorm | Spatial only | Yes | Style transfer |
| **GroupNorm** | **Channels (grouped) × spatial** | **Yes** | **Yes (U-Net convs)** |

### PyTorch Implementation from Scratch

```python
import torch
import torch.nn as nn


def group_norm_manual(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Manual GroupNorm implementation to see what's happening inside.

    Args:
        x:          (B, C, H, W)
        num_groups: number of channel groups (C must be divisible by num_groups)
        weight:     (C,) learnable scale (gamma)
        bias:       (C,) learnable shift (beta)

    Returns:
        normalized tensor of shape (B, C, H, W)
    """
    B, C, H, W = x.shape
    assert C % num_groups == 0, "C must be divisible by num_groups"
    G = num_groups
    C_per_group = C // G

    # Reshape: (B, G, C_per_group, H, W)
    x_grouped = x.view(B, G, C_per_group, H, W)

    # Compute mean and variance over [C_per_group, H, W] for each (B, G)
    mean = x_grouped.mean(dim=[2, 3, 4], keepdim=True)   # (B, G, 1, 1, 1)
    var  = x_grouped.var(dim=[2, 3, 4], keepdim=True, unbiased=False)

    # Normalize
    x_norm = (x_grouped - mean) / (var + eps).sqrt()     # (B, G, C/G, H, W)

    # Reshape back
    x_norm = x_norm.view(B, C, H, W)

    # Apply learnable affine parameters
    # weight/bias are (C,) — broadcast over (B, H, W)
    return x_norm * weight[None, :, None, None] + bias[None, :, None, None]


class GroupNormScratch(nn.Module):
    """GroupNorm implemented from scratch with learnable parameters."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.num_groups = num_groups
        self.eps        = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias   = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return group_norm_manual(x, self.num_groups, self.weight, self.bias, self.eps)


# --- Verify against PyTorch's built-in ---
if __name__ == "__main__":
    B, C, H, W = 2, 32, 8, 8
    num_groups  = 8
    x = torch.randn(B, C, H, W)

    # Our implementation
    gn_ours = GroupNormScratch(num_groups, C)

    # PyTorch built-in
    gn_torch = nn.GroupNorm(num_groups, C, eps=1e-6)

    # Copy the same weights
    gn_torch.weight.data = gn_ours.weight.data.clone()
    gn_torch.bias.data   = gn_ours.bias.data.clone()

    out_ours  = gn_ours(x)
    out_torch = gn_torch(x)

    max_diff = (out_ours - out_torch).abs().max().item()
    print(f"Max difference vs nn.GroupNorm: {max_diff:.2e}")   # should be ~1e-7

    # Show that batch size doesn't affect result
    x_b1 = x[:1]   # batch size 1
    out_b1 = gn_ours(x_b1)
    print(f"Works with B=1: {out_b1.shape}")                   # (1, 32, 8, 8)
```

**Expected output:**
```
Max difference vs nn.GroupNorm: ~1e-07
Works with B=1: torch.Size([1, 32, 8, 8])
```

### GroupNorm in Practice

In Stable Diffusion's U-Net, **num_groups=32** is used almost everywhere. The channel counts (128, 256, 512, 1024) are all multiples of 32, so this divides evenly. You'll see:

```python
# Typical pattern inside a ResBlock:
self.norm = nn.GroupNorm(32, out_channels, eps=1e-6, affine=True)
```

---

## Summary

| Concept | Where it appears in SD | Key formula |
|---|---|---|
| KL Divergence | VAE training, ELBO loss | $-\frac{1}{2}\sum(1 + \log\sigma^2 - \mu^2 - \sigma^2)$ |
| ELBO | VAE objective | $\mathbb{E}[\log p(x\|z)] - D_{KL}(q \| p)$ |
| Bayes' Theorem | Motivation for encoder | $p(z\|x) \propto p(x\|z)p(z)$ |
| Multi-Head Attention | Cross-attention (text cond.), self-attention in transformer blocks | $\text{softmax}(QK^T/\sqrt{d_k})V$ |
| ResBlock | Every level of U-Net, VAE encoder/decoder | $y = F(x) + x$ |
| GroupNorm | Normalization in all conv blocks | Normalize per group per sample |

**Next:** `01_architecture_overview.md` — how these building blocks assemble into the full Stable Diffusion pipeline.
