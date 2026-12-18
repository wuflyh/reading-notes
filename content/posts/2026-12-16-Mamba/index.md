---
title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
date: 2026-12-16T13:22:43-08:00
tags:
  - Transformer
  - Mamba
  - SSM
categories:
  - ML Fundamentals
math: true
draft: false
meta:
  authors: [Albert Gu and Tri Dao]
  venue: "COLM"
  url: "https://arxiv.org/abs/2312.00752"
  year: 2024
  month: 05
  rating: 4
---
{{< paper >}}

## 1. Summary

The paper introduces a new neural network architecture designed to rival Transformers in modeling power while avoiding their quadratic computational bottleneck on long sequences.

##### The Core Problem: Attention vs. Prior SSMs

- **Transformers (Self-Attention):** Excel at dense, discrete data like language because they can dynamically route information between any two tokens in a context window. However, they scale quadratically ($O(L^2)$) with sequence length during training and require a growing Key-Value (KV) cache during inference, making long contexts expensive.
    
- **Prior Structured State Space Models (e.g., S4):** Combine properties of RNNs and CNNs to achieve linear or near-linear scaling. However, prior SSMs rely on **Linear Time Invariance (LTI)**—meaning their internal transition parameters ($\Delta, A, B, C$) remain fixed across every timestep. While LTI works well for continuous signals (like audio), it prevents the model from performing **content-based reasoning** (such as selectively focusing on specific tokens or ignoring filler words in text).
##### Key Technical Contributions

- **The Selection Mechanism (Selective SSMs / S6):**
    
    Gu and Dao remove the LTI constraint by making key SSM parameters ($\Delta, B, C$) functions of the current input token $x_t$.
    
    - Allowing the step size $\Delta$ to vary per token acts similarly to a gating mechanism in an RNN: a large $\Delta$ resets the hidden state and focuses heavily on the current input, while a small $\Delta$ ignores the current input and preserves existing long-term state.
        
    - This enables the model to compress context selectively—filtering out irrelevant noise and retaining critical information indefinitely.
        
- **Hardware-Aware Parallel Scan Algorithm:**
    
    Making parameters input-dependent breaks the ability to compute the model using fast global convolutions (Fast Fourier Transforms), forcing it to run in recurrent mode. Naive recurrence requires materializing a massive expanded hidden state in slow GPU High Bandwidth Memory (HBM). To solve this, the authors designed a hardware-aware algorithm (inspired by **FlashAttention**) that:
    
    1. Uses a **parallel associative scan** to compute the recurrence in parallel rather than strictly sequentially.
        
    2. Performs kernel fusion and recomputation to keep the expanded hidden states inside fast on-chip **GPU SRAM**, avoiding expensive memory I/O bottlenecks.
        
    3. Runs up to **3× faster** on A100 GPUs than previous convolution-based SSMs while maintaining true linear ($O(L)$) scaling.
        
- **Simplified Homogeneous Architecture (Mamba Block):**
    
    Instead of alternating between sequence-mixing blocks (Attention) and channel-mixing blocks (MLPs) like a standard Transformer, Mamba merges them into a single, homogeneous block (combining H3-style SSM layers with gated MLP-style projections) that is stacked uniformly.

##### Key Results & Impact

- **Throughput & Memory:** Mamba achieves **5× higher inference throughput** than Transformers of comparable size because it maintains a fixed-size recurrent state rather than a growing KV cache.
    
- **Million-Token Context:** Performance scales cleanly with context length, showing continuous improvements on real data up to **1 million tokens**.
    
- **Language Modeling:** Mamba is the first linear-time model to match or exceed strong Transformer baselines (such as LLaMA-style recipes). Notably, **Mamba-3B** outperforms Pythia-3B across pretraining and downstream reasoning tasks, matching the quality of Transformers twice its size (such as Pythia-7B).
    
- **Cross-Domain Versatility:** Beyond text, Mamba achieves state-of-the-art results on synthetic memory benchmarks (like selective copying and induction heads), **audio waveform generation**, and **long-context genomics** (DNA modeling).
## 2. Implementation - Training
#### **Pure PyTorch Reference Implementation** (zero custom CUDA dependencies, works on CPU/MPS/CUDA, numerically matches the official `mamba-ssm` forward and backward passes)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight


class MambaBlock(nn.Module):
    """
    Pure PyTorch implementation of a single Mamba block (Gu & Dao, 2023).
    Tensor shape conventions:
      B: batch size
      L: sequence length
      D: d_model (model channel width)
      D_in: expand * D (expanded inner channel width, typically 2 * D)
      N: d_state (latent SSM state dimension, typically 16)
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank is None else dt_rank

        # 1. Input projection: splits into main SSM branch (x) and gating branch (z)
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)

        # 2. Local 1D depthwise causal convolution (width = d_conv)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )

        # 3. Input-dependent projections for (dt_rank, B, C)
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False
        )

        # 4. Low-rank projection for step size Delta: (dt_rank -> d_inner)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Initialize dt_proj bias so softplus(bias) lies uniformly in [dt_min, dt_max]
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))  # inverse softplus
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        # 5. S4D-Real initialization for diagonal matrix A: [-1, -2, ..., -N] per channel
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))  # stored in log-space to keep A < 0

        # 6. Skip connection parameter D (per inner channel)
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 7. Output projection back to d_model
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def selective_scan(
        self,
        u: torch.Tensor,      # (B, L, D_in)
        delta: torch.Tensor,  # (B, L, D_in)
        A: torch.Tensor,      # (D_in, N)
        B: torch.Tensor,      # (B, L, N)
        C: torch.Tensor,      # (B, L, N)
        D: torch.Tensor,      # (D_in,)
    ) -> torch.Tensor:
        """
        Reference selective scan (S6).
        Note: In production, this loop is replaced by Tri Dao's fused CUDA
        parallel associative scan kernel to avoid materializing (B, L, D_in, N) in HBM.
        """
        batch, seq_len, d_in = u.shape
        n = A.shape[1]

        # Discretize continuous parameters (A, B) -> (A_bar, B_bar)
        # deltaA: (B, L, D_in, N) = exp(delta * A)
        deltaA = torch.exp(torch.einsum("bld,dn->bldn", delta, A))
        # Simplified ZOH / Euler discretization for B_bar * u: (B, L, D_in, N)
        deltaB_u = torch.einsum("bld,bln,bld->bldn", delta, B, u)

        # Recurrent scan across sequence length L
        h = torch.zeros((batch, d_in, n), device=u.device, dtype=deltaA.dtype)
        ys = []
        for t in range(seq_len):
            h = deltaA[:, t] * h + deltaB_u[:, t]        # (B, D_in, N)
            y_t = torch.einsum("bdn,bn->bd", h, C[:, t]) # (B, D_in)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, L, D_in)
        y = y + u * D               # residual skip connection
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D) -> out: (B, L, D)
        """
        _, seq_len, _ = x.shape

        # Project and split into SSM path (x_branch) and gate path (z)
        xz = self.in_proj(x)  # (B, L, 2 * D_in)
        x_branch, z = xz.chunk(2, dim=-1)  # each (B, L, D_in)

        # Causal 1D convolution along sequence dimension
        x_branch = x_branch.transpose(1, 2)  # (B, D_in, L)
        x_branch = self.conv1d(x_branch)[:, :, :seq_len]  # causal slice
        x_branch = x_branch.transpose(1, 2)  # (B, L, D_in)
        x_branch = F.silu(x_branch)

        # Compute input-dependent SSM parameters (Delta, B, C)
        x_dbl = self.x_proj(x_branch)  # (B, L, dt_rank + 2*N)
        dt, B_param, C_param = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt))  # (B, L, D_in), strictly > 0
        A = -torch.exp(self.A_log.float())    # (D_in, N), strictly < 0

        # Run Selective SSM
        y = self.selective_scan(x_branch, delta, A, B_param, C_param, self.D)

        # Multiplicative SwiGLU-style gating & output projection
        y = y * F.silu(z)
        return self.out_proj(y)


class MambaLM(nn.Module):
    """Minimal Mamba Language Model for next-token prediction."""
    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": RMSNorm(d_model),
                "mixer": MambaBlock(d_model=d_model),
            })
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight  # weight tying

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)  # (B, L, D)
        for layer in self.layers:
            # Pre-norm + residual connection
            x = x + layer["mixer"](layer["norm"](x))
        x = self.norm_f(x)
        return self.lm_head(x)  # (B, L, vocab_size)


# ==========================================
# Example Training Loop
# ==========================================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab_size = 1000
    batch_size, seq_len = 8, 128

    model = MambaLM(vocab_size=vocab_size, d_model=256, n_layers=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    model.train()
    for step in range(20):
        # Synthetic token sequences: inputs and next-token targets
        tokens = torch.randint(0, vocab_size, (batch_size, seq_len + 1), device=device)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]

        optimizer.zero_grad()
        logits = model(inputs)  # (B, L, vocab_size)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
        loss.backward()

        # Gradient clipping is standard practice for SSM stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % 5 == 0:
            print(f"Step {step:02d} | Loss: {loss.item():.4f}")
```
##### End-to-End Variable & Equation Map

| **Code Variable**                    | **Shape**         | **Math Symbol**               | **Mathematical Formula / Definition**                                                                |
| ------------------------------------ | ----------------- | ----------------------------- | ---------------------------------------------------------------------------------------------------- |
| `x` (input)                          | `(B, L, D)`       | $\tilde{x}_t$                 | Input token sequence from previous layer / RMSNorm                                                   |
| `x_branch` (after `in_proj`)         | `(B, L, D_in)`    | $u_t$                         | Main projected branch before local convolution ($D_{\text{in}} = E \cdot D = 2D$)                    |
| `z`                                  | `(B, L, D_in)`    | $z_t$                         | Multiplicative gating branch ($\text{SiLU}(z_t)$)                                                    |
| `x_branch` (after `conv1d` + `silu`) | `(B, L, D_in)`    | $x_t$                         | **Actual input to the SSM** after local $K=4$ causal convolution                                     |
| `dt`                                 | `(B, L, dt_rank)` | $s_\Delta(x_t)$               | Low-rank projection $W_{\text{down}} x_t$                                                            |
| `delta`                              | `(B, L, D_in)`    | $\Delta_t$                    | $\text{softplus}(W_{\text{up}} s_\Delta(x_t) + b_\Delta) > 0$                                        |
| `A`                                  | `(D_in, N)`       | $\mathbf{A}$                  | $-\exp(\mathbf{A}_{\text{log}}) < 0$ (continuous diagonal decay matrix)                              |
| `B_param`                            | `(B, L, N)`       | $\mathbf{B}_t$                | $W_B x_t$ (input-to-state projection)                                                                |
| `C_param`                            | `(B, L, N)`       | $\mathbf{C}_t$                | $W_C x_t$ (state-to-output projection)                                                               |
| `deltaA`                             | `(B, L, D_in, N)` | $\overline{\mathbf{A}}_t$     | $\exp(\Delta_t \otimes \mathbf{A})$ (discretized state transition)                                   |
| `deltaB_u`                           | `(B, L, D_in, N)` | $\overline{\mathbf{B}}_t x_t$ | $\Delta_t \otimes \mathbf{B}_t \otimes x_t$ (discretized input term)                                 |
| `h`                                  | `(B, D_in, N)`    | $h_t$                         | $h_t = \overline{\mathbf{A}}_t \odot h_{t-1} + \overline{\mathbf{B}}_t x_t$ (recurrent latent state) |
| `D`                                  | `(D_in,)`         | $\mathbf{D}$                  | Learned skip-connection weight                                                                       |
| `y` (after `selective_scan`)         | `(B, L, D_in)`    | $y_t$                         | $y_t = \mathbf{C}_t h_t + \mathbf{D} \odot x_t$                                                      |
| `out_proj(y * silu(z))`              | `(B, L, D)`       | $o_t$                         | $W_{\text{out}}(y_t \odot \text{SiLU}(z_t))$                                                         |
$B$: batch_size (`4` – `64`), the number of sequences processed in parallel

$L$: seq_len (`1024` – `1M+`), the number of tokens in each sequence

$D$: d_model (`768` – `2560`), the model embedding width or the number of channels (expanded to $D_{\text{in}} = 2D$ inside the block)

$N$: d_state (16), the latent state size per channel (number of memory slots in $h_t$ for each channel). Each channel keeps $N$ separate running states. Across all inner channels in a layer, the full hidden state `ssm_state` has shape `(B, D_in, N)`—meaning each sequence carries $D_{\text{in}} \times N$ total floats of compressed history per layer.

`d_conv` is the **kernel width ($K$)** of the 1D depthwise causal convolution (`nn.Conv1d`) that runs right before the SSM. Typically `d_conv = 4`. For each channel, it mixes the current token with the **`d_conv - 1` immediately preceding tokens** (e.g., for `d_conv = 4`, it computes a weighted sum over $[u_{t-3}, u_{t-2}, u_{t-1}, u_t]$).

`dt_rank`is the **bottleneck dimension (low-rank projection size)** used to compute the step size $\Delta_t \in \mathbb{R}^{D_{\text{in}}}$. It is the intermediate width $R$ in the low-rank factorization: $$\Delta_t = \text{softplus}\!\left(\underbrace{W_{\text{up}}}_{(D_{\text{in}} \times R)} \underbrace{W_{\text{down}}}_{(R \times D_{\text{in}})} x_t + b_\Delta\right)$$
##### Step 1: Parameter Initialization (`__init__`)
Two special initializations in `__init__` are critical for training stability and long-range memory:
- **Why `A_log` is stored in log-space(line 76-78):** In `forward()`, `A = -torch.exp(self.A_log.float())` guarantees every entry of $\mathbf{A}$ is strictly negative ($A_{d,n} \in \{-1, -2, \dots, -N\}$ at step 0). Because $\overline{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A})$ and $\Delta_t > 0$, negative $\mathbf{A}$ guarantees $0 < \overline{\mathbf{A}}_t < 1$, preventing the recurrent state $h_t$ from exploding exponentially over long sequences.
    
- **Why `inv_dt` is used (line 72):** Since $\Delta_t = \text{softplus}(\dots) = \log(1 + e^{(\cdot)})$, initializing the bias with the exact inverse function $\text{softplus}^{-1}(\Delta) = \Delta + \log(1 - e^{-\Delta})$ ensures the initial step sizes $\Delta_0$ span $[0.001, 0.1]$ across channels—giving the model both long-horizon ($\Delta \approx 0.001$) and short-horizon ($\Delta \approx 0.1$) filters from step 0.

##### Step 2: Input Expansion & Dual-Branch Split (`forward`)
- **Math(line 128-129):**
    
    $$[u_t, z_t] = W_{\text{in}} \tilde{x}_t$$
    
- **Purpose:** Mamba merges the Transformer's sequence-mixing layer and gated MLP block into one unified block. It expands the model width $D \to D_{\text{in}}$ (typically $2D$) and splits into two parallel paths: `x_branch` ($u_t$, which goes through the SSM) and `z` ($z_t$, which acts as a SwiGLU-style multiplicative gate at the end).

##### Step 3: Local Causal 1D Convolution (`forward`)
- **Math(line 133):**
    
    $$x_t = \text{SiLU}\!\left(\sum_{k=0}^{K-1} w_k \odot u_{t - (K - 1 - k)} + b_{\text{conv}}\right)$$
    
- **Critical detail (`[:, :, :seq_len]`):** `nn.Conv1d` with `padding = d_conv - 1` pads both the left and right ends of the sequence. Slicing `[:, :, :seq_len]` discards the right-padded outputs, keeping only outputs that depend on $[u_{t-3}, u_{t-2}, u_{t-1}, u_t]$ (strict causality). The resulting tensor `x_branch` is now **$x_t$** in the SSM equations.
##### Step 4: The Selection Mechanism (`forward`)
- **Math (line 138-142, Section 3.2 of the paper):**
    
    $$\Delta_t = \tau_\Delta\!\left(b_\Delta + W_{\text{up}}(W_{\text{down}} x_t)\right), \quad \mathbf{B}_t = W_B x_t, \quad \mathbf{C}_t = W_C x_t$$
    
- **Critical detail:** Instead of three separate linear layers on `x_branch`, `self.x_proj` fuses the projections for `dt`, `B_param`, and `C_param` into a single matrix multiplication for efficiency, then splits them along the last dimension. Applying `F.softplus` enforces $\Delta_t > 0$.
##### Step 5: Discretization (`selective_scan`)
**Math (line86-119, Section 2 & 3.3 of the paper):**

1. **(line 105)Exact ZOH for $\overline{\mathbf{A}}_t$:**
    
    $$\overline{\mathbf{A}}_t = \exp(\Delta_t \otimes \mathbf{A})$$
    
    Because $\mathbf{A}$ is diagonal, matrix exponential reduces to element-wise scalar exponentiation (`torch.exp`). The `einsum("bld,dn->bldn")` broadcasts `delta` `(B, L, D_in)` against `A` `(D_in, N)` into the 4D tensor `(B, L, D_in, N)`.
    
2. **(line 107)Simplified Euler / ZOH approximation for $\overline{\mathbf{B}}_t u_t$:**
    
    $$\overline{\mathbf{B}}_t x_t \approx (\Delta_t \otimes \mathbf{B}_t) \odot x_t$$
    
    _(Note: Inside `selective_scan`, the argument `u` is actually `x_branch`—the post-Conv1D signal $x_t$.)_ As noted in Section 3.3 of the paper, Mamba replaces the exact ZOH formula $(\Delta \mathbf{A})^{-1}(\exp(\Delta \mathbf{A}) - \mathbf{I})\Delta \mathbf{B}$ with the first-order Euler approximation $\Delta \mathbf{B}$ because it simplifies the backward pass and performs identically in practice.
##### Step 6: Recurrent Scan, Readout & Output Gating (`selective_scan` + `forward`)
- **Math(line 110-118):**

$$h_t = \overline{\mathbf{A}}_t \odot h_{t-1} + \overline{\mathbf{B}}_t x_t$$

$$y_t = \left(\mathbf{C}_t h_t + \mathbf{D} \odot x_t\right) \odot \text{SiLU}(z_t)$$

$$o_t = W_{\text{out}} y_t$$
- **Critical details:**

- `deltaA[:, t] * h` is **element-wise multiplication** because $\overline{\mathbf{A}}_t$ is diagonal.
    
- `einsum("bdn,bn->bd", h, C[:, t])` sums over the latent state dimension $N$ (`n`), collapsing the `(B, D_in, N)` state back down to `(B, D_in)` using the shared readout vector $\mathbf{C}_t \in \mathbb{R}^N$.
    
- `u * D` adds a direct residual skip path per channel ($\mathbf{D}x_t$ from classical state space equations), and `y * F.silu(z)` applies the multiplicative output gate before `out_proj` maps `(B, L, D_in)` back to `(B, L, D)`. Here u corresponds to **$x_t$** (the input sequence to the SSM layer), while **$\mathbf{D}$**(not the dimension D) in the full classical State Space Model output equation $y(t) = \mathbf{C}h(t) + \mathbf{D}x(t)$ with shape (D_in,) - one learned scalar per inner channel, initialized to all ones (`nn.Parameter(torch.ones(self.d_inner))`).

#### The architecture diagram of a Mamba block
![](Mamba-block.png)
#### Fast GPU Training with the Official `mamba-ssm` Package
```python
# Install: pip install mamba-ssm causal-conv1d
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


class FastMambaLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 768, n_layers: int = 12):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": nn.RMSNorm(d_model),
                "mixer": Mamba(
                    d_model=d_model,  # Model dimension D
                    d_state=16,       # SSM state expansion factor N
                    d_conv=4,         # Local causal convolution width
                    expand=2,         # Block expansion factor E
                ),
            })
            for _ in range(n_layers)
        ])
        self.norm_f = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = x + layer["mixer"](layer["norm"](x))
        return self.lm_head(self.norm_f(x))


# Mixed-precision (bf16) training step on CUDA
device = "cuda"
model = FastMambaLM(vocab_size=32000, d_model=768, n_layers=12).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)

tokens = torch.randint(0, 32000, (4, 4096), device=device)
inputs, targets = tokens[:, :-1], tokens[:, 1:]

optimizer.zero_grad()
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, 32000), targets.reshape(-1))

loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```
## 3. Implementation - Inference
#### PyTorch Mamba Inference Implementation (Prefill + O(1) Step)
```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank is None else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def allocate_inference_cache(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocates fixed-size O(1) cache tensors regardless of max generation length."""
        conv_state = torch.zeros(
            batch_size, self.d_inner, self.d_conv, device=device, dtype=dtype
        )
        ssm_state = torch.zeros(
            batch_size, self.d_inner, self.d_state, device=device, dtype=torch.float32
        )
        return conv_state, ssm_state

    def prefill(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> torch.Tensor:
        """
        Processes the full initial prompt x of shape (B, L, D) and populates
        conv_state and ssm_state in-place for subsequent single-token decoding.
        """
        batch, seq_len, _ = x.shape
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)  # (B, L, D_in)

        # Save the last `d_conv` inputs into conv_state for future steps
        x_conv_in = x_branch.transpose(1, 2)  # (B, D_in, L)
        if seq_len >= self.d_conv:
            conv_state.copy_(x_conv_in[:, :, -self.d_conv:])
        else:
            conv_state.zero_()
            conv_state[:, :, -seq_len:].copy_(x_conv_in)

        # Causal 1D conv across prompt
        x_branch = self.conv1d(x_conv_in)[:, :, :seq_len].transpose(1, 2)
        x_branch = F.silu(x_branch)

        # Project input-dependent SSM parameters
        x_dbl = self.x_proj(x_branch)
        dt, B_param, C_param = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())

        deltaA = torch.exp(torch.einsum("bld,dn->bldn", delta, A))
        deltaB_u = torch.einsum("bld,bln,bld->bldn", delta, B_param, x_branch)

        # Scan through prompt and update ssm_state in-place
        ys = []
        for t in range(seq_len):
            ssm_state.copy_(deltaA[:, t] * ssm_state + deltaB_u[:, t])
            y_t = torch.einsum("bdn,bn->bd", ssm_state, C_param[:, t].float())
            ys.append(y_t.to(x.dtype))

        y = torch.stack(ys, dim=1) + x_branch * self.D
        y = y * F.silu(z)
        return self.out_proj(y)

    def step(
        self,
        x: torch.Tensor,          # (B, 1, D) -> single token
        conv_state: torch.Tensor, # (B, D_in, d_conv)
        ssm_state: torch.Tensor,  # (B, D_in, N)
    ) -> torch.Tensor:
        """
        O(1) constant-time single-token decoding step.
        Updates conv_state and ssm_state in-place.
        """
        x_squeezed = x.squeeze(1)  # (B, D)
        xz = self.in_proj(x_squeezed)  # (B, 2 * D_in)
        x_branch, z = xz.chunk(2, dim=-1)  # (B, D_in)

        # 1. Update 1D causal convolution ring buffer (shift left by 1, insert new token)
        conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
        conv_state[:, :, -1] = x_branch

        # Compute dot product with conv1d weights manually for the single timestep
        # conv1d.weight has shape (D_in, 1, d_conv)
        x_conv = torch.sum(conv_state * self.conv1d.weight.squeeze(1), dim=-1)
        if self.conv1d.bias is not None:
            x_conv = x_conv + self.conv1d.bias
        x_branch = F.silu(x_conv)  # (B, D_in)

        # 2. Compute input-dependent parameters for this single token
        x_dbl = self.x_proj(x_branch)  # (B, dt_rank + 2*N)
        dt, B_param, C_param = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(dt))  # (B, D_in)
        A = -torch.exp(self.A_log.float())    # (D_in, N)

        # 3. Single-step SSM recurrence: h_t = A_bar * h_{t-1} + B_bar * x_t
        # deltaA: (B, D_in, N), deltaB_u: (B, D_in, N)
        deltaA = torch.exp(delta.unsqueeze(-1).float() * A.unsqueeze(0))
        deltaB_u = (
            delta.unsqueeze(-1).float()
            * B_param.unsqueeze(1).float()
            * x_branch.unsqueeze(-1).float()
        )
        ssm_state.copy_(deltaA * ssm_state + deltaB_u)

        # 4. Readout: y_t = C_t * h_t + D * x_t
        y = torch.einsum("bdn,bn->bd", ssm_state, C_param.float()).to(x.dtype)
        y = y + x_branch * self.D

        # 5. Output gating & projection
        y = y * F.silu(z)
        return self.out_proj(y).unsqueeze(1)  # (B, 1, D)


class MambaLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, n_layers: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": RMSNorm(d_model),
                "mixer": MambaBlock(d_model=d_model),
            })
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

    def allocate_inference_cache(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            layer["mixer"].allocate_inference_cache(batch_size, dtype, device)
            for layer in self.layers
        ]

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """
        Autoregressive text generation using fixed-memory O(1) recurrent steps.
        """
        batch_size = prompt_ids.shape[0]
        device = prompt_ids.device
        dtype = self.embedding.weight.dtype

        # 1. Allocate fixed-size cache for all layers
        caches = self.allocate_inference_cache(batch_size, dtype, device)

        # 2. Prefill phase: process prompt tokens
        x = self.embedding(prompt_ids)  # (B, L_prompt, D)
        for layer, (conv_state, ssm_state) in zip(self.layers, caches):
            x = x + layer["mixer"].prefill(layer["norm"](x), conv_state, ssm_state)
        logits = self.lm_head(self.norm_f(x[:, -1:, :]))  # (B, 1, vocab_size)

        generated = [prompt_ids]

        # 3. Decoding loop: O(1) memory & compute per token
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            generated.append(next_token)

            # Advance state by 1 token via step()
            x = self.embedding(next_token)  # (B, 1, D)
            for layer, (conv_state, ssm_state) in zip(self.layers, caches):
                x = x + layer["mixer"].step(layer["norm"](x), conv_state, ssm_state)
            logits = self.lm_head(self.norm_f(x))

        return torch.cat(generated, dim=1)


# ==========================================
# Example Inference Run & Equivalence Check
# ==========================================
if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab_size = 1000
    model = MambaLM(vocab_size=vocab_size, d_model=128, n_layers=2).to(device).eval()

    prompt = torch.randint(0, vocab_size, (2, 10), device=device)
    output_ids = model.generate(prompt, max_new_tokens=20, temperature=0.8, top_k=50)
    print(f"Prompt shape:    {prompt.shape}")
    print(f"Generated shape: {output_ids.shape}")

    # Sanity check: verify step-by-step decoding matches full-sequence prefill numerically
    with torch.inference_mode():
        # Full sequence pass
        c_full = model.allocate_inference_cache(2, torch.float32, torch.device(device))
        x_full = model.embedding(prompt)
        for layer, (cs, ss) in zip(model.layers, c_full):
            x_full = x_full + layer["mixer"].prefill(layer["norm"](x_full), cs, ss)
        out_full = model.lm_head(model.norm_f(x_full))

        # Token-by-token step pass
        c_step = model.allocate_inference_cache(2, torch.float32, torch.device(device))
        outs_step = []
        for t in range(prompt.shape[1]):
            xt = model.embedding(prompt[:, t : t + 1])
            for layer, (cs, ss) in zip(model.layers, c_step):
                xt = xt + layer["mixer"].step(layer["norm"](xt), cs, ss)
            outs_step.append(model.lm_head(model.norm_f(xt)))
        out_step = torch.cat(outs_step, dim=1)

        max_diff = (out_full - out_step).abs().max().item()
        print(f"Max numerical difference (prefill vs step): {max_diff:.2e}")
```
##### Step 1 (line 51-61). Allocating the Fixed-Size Cache (`allocate_inference_cache`)
- **Constant memory footprint:** Notice that `seq_len` ($L$) is **not** a parameter here. Whether you generate 50 tokens or 50,000 tokens, the cache size per layer never grows.
    
- **Precision choice (`ssm_state` in `float32`):** Even if the model runs in `fp16` or `bf16`, `ssm_state` is allocated in `float32`. Because the hidden state is multiplied repeatedly by $\overline{\mathbf{A}}_t$ at every single step, keeping it in `float32` prevents cumulative rounding error and numerical drift over long generations.
##### Step 2. Prompt Processing (`prefill`)
When the user submits an initial prompt of length $L$ (e.g., `(B, L, D)`), the model runs `prefill()` once per layer to compute the prompt's outputs **and** populate both cache tensors in-place.
- **line 78-83: Handling short vs. long prompts for `conv_state`**
    
    - If the prompt is at least `d_conv` tokens long ($L \ge 4$), we copy the **last 4 projected tokens** (`x_conv_in[:, :, -self.d_conv:]`) straight into `conv_state`.
        
    - If the prompt is shorter than `d_conv` (e.g., $L = 2$), we zero-pad the front and place the 2 tokens at the right end so that step $t$ lines up identically with causal left-padding.
        
- **line 102-105: In-place SSM state update**
	- After the loop finishes, `ssm_state` holds $h_{L-1}$—the exact compressed summary of the entire prompt—ready for the first generated token.
##### Step 3. Constant-Time Single-Token Decoding (`step`)
For every new token generated after the prompt, `step()` receives `x` of shape `(B, 1, D)` and executes five fast operations:
###### 3.1  Shift the `conv_state` ring buffer (instead of calling `nn.Conv1d`)
- **line 126-127:** `torch.roll(..., shifts=-1)` shifts `[u_{t-3}, u_{t-2}, u_{t-1}, u_t]` left by one slot, dropping the oldest token (`u_{t-3}`), and writes the new token into the rightmost slot (`[:, :, -1]`).
    
- **line 129-134:** Because there is only 1 timestep to compute, the convolution simplifies to a direct **element-wise multiply-and-sum** between `conv_state` `(B, D_in, d_conv)` and the squeezed kernel weights `(D_in, d_conv)`
###### 3.2 Compute single-token selection parameters
**line 136-142:** `x_proj` and `dt_proj` produce `delta` `(B, D_in)`, `B_param` `(B, N)`, and `C_param` `(B, N)` for just this single token.
###### 3.3 (line 144-152). Discretize and update `ssm_state` in-place 
- Unlike training (which uses 4D tensors of shape `(B, L, D_in, N)`), here `deltaA` and `deltaB_u` are **3D tensors `(B, D_in, N)`** with no sequence dimension $L$.
    
- `ssm_state.copy_(...)` overwrites $h_{t-1}$ with $h_t$ in-place.
###### 3.4 (line 154-156). Readout + skip connection
`y = torch.einsum("bdn,bn->bd", ssm_state, C_param.float()) + x_branch * self.D` collapses the latent dimension $N$ back down to `(B, D_in)`

###### 3.5 (line 158-160). Output gating & projection
Multiplies by `F.silu(z)` and projects `(B, D_in)` back to `(B, 1, D)` via `out_proj`.

##### 4. The Autoregressive Generation Loop (`generate`)
- **Step A(line 186) (`@torch.inference_mode()`):** Disables autograd tracking and version counters for lower overhead than `torch.no_grad()`.
    
- **Step B (line 208) (Prefill only reads the last logit):** After `prefill()` returns `(B, L_prompt, D)`, we only pass the **final token position** `x[:, -1:, :]` into `norm_f` and `lm_head` to sample the first new token—avoiding wasted vocabulary projection compute on earlier prompt positions.
    
- **Step C (line 213-227, Loop):** Each iteration feeds only the 1 newly sampled token `(B, 1)` back into `embedding` and `step()`.

##### 5. The Equivalence Sanity Check (`__main__`)
At the bottom of the script, the test feeds the same prompt `(2, 10)` through two paths:
- **`prefill()`** (full sequence at once, shape `(2, 10, D)`)
- **`step()`** called 10 times in a loop (one token at a time, shape `(2, 1, D)`)
Because `conv_state` preserves the exact 4-token window and `ssm_state` preserves the exact recurrent state $h_t$ across steps, `max_diff` between the two outputs is at floating-point machine precision (~`1e-6` or smaller in `float32`). This is the standard unit test used when writing custom fused CUDA/Triton kernels for state-space models.
## 4. Supplemental
##### 4.1 S6 achieves $O(L)$ linear time complexity during training

Even though it cannot use FFT convolutions—because a linear recurrence is an **associative operation**, allowing it to be computed in parallel using a **parallel associative scan** (Blelloch prefix sum) with a total work complexity of $O(L)$ rather than $O(L^2)$.

###### Why Naive Recurrence Looks Sequential (and Why Attention is $O(L^2)$)

- **Self-Attention ($O(L^2)$):** Computes pairwise interactions between every token $i$ and every earlier token $j \le i$. Doubling sequence length $L$ quadruples the operations.
    
- **Naive Sequential RNN ($O(L)$ work, $O(L)$ sequential steps):** Computing $h_t = \overline{\mathbf{A}}_t h_{t-1} + \overline{\mathbf{B}}_t x_t$ one token at a time performs $O(L)$ total operations, which is already mathematically linear in $L$. However, on a GPU, running $L$ strictly sequential steps leaves thousands of cores idle because step $t$ waits for step $t-1$.

###### How Parallel Associative Scan Makes S6 Both $O(L)$ Work and Parallel

Even though $\overline{\mathbf{A}}_t$ and $\overline{\mathbf{B}}_t$ change at every timestep $t$, the recurrence $h_t = \overline{\mathbf{A}}_t h_{t-1} + \overline{\mathbf{B}}_t x_t$ is still **linear** in $h_{t-1}$. Any linear recurrence can be framed as a prefix scan over pairs $(a_t, b_t)$, where $a_t = \overline{\mathbf{A}}_t$ and $b_t = \overline{\mathbf{B}}_t x_t$.

Define a binary associative operator $\bullet$ combining two adjacent steps:

$$(a_1, b_1) \bullet (a_2, b_2) = \left(a_2 a_1, \; a_2 b_1 + b_2\right)$$

Because $\overline{\mathbf{A}}_t$ is a **diagonal matrix** (represented as an $N$-vector per channel rather than a dense $N \times N$ matrix), multiplying $a_2 a_1$ is just element-wise vector multiplication taking $O(N)$ operations instead of $O(N^3)$ matrix multiplication.

###### Two-Pass Work-Efficient Scan (Blelloch Algorithm)

Instead of computing all prefixes sequentially, a parallel scan computes all $h_1, h_2, \dots, h_L$ in **two tree-structured sweeps** across the sequence length $L$:

1. **Up-Sweep (Reduce Pass):** Pairs adjacent elements $(t=1,2), (t=3,4), \dots$ in parallel, building a binary reduction tree up to the root.
    
    - Operations at level 1: $L/2$
        
    - Operations at level 2: $L/4$
        
    - Total work across all $\log_2 L$ levels: $\frac{L}{2} + \frac{L}{4} + \frac{L}{8} + \dots = L - 1 = O(L)$
        
2. **Down-Sweep Pass:** Propagates partial states back down the tree to fill in every intermediate timestep $h_t$.
    
    - Total work across all $\log_2 L$ levels: $O(L)$

|**Metric**|**Self-Attention**|**Prior SSMs (S4 via FFT)**|**Mamba (S6 via Parallel Scan)**|
|---|---|---|---|
|**Total FLOPs (Work)**|$O(B L^2 D)$|$O(B L \log L \cdot D)$|**$O(B L D N)$** _(strictly linear in $L$)_|
|**Parallel Depth (Wall-Clock Steps)**|$O(1)$|$O(\log L)$|**$O(\log L)$**|
|**Memory Complexity**|$O(B L^2)$|$O(B L D)$|**$O(B L D)$** _(with SRAM kernel fusion)_|
###### Why Kernel Fusion is Essential to Keep it Linear in Practice

Mathematically, the parallel scan performs $O(B L D N)$ operations—linear in $L$, since $D$ and $N$ are fixed model hyperparameters (e.g., $D=2048, N=16$).

However, in standard PyTorch without a custom CUDA kernel, materializing the 4D state tensor $h$ of shape `(B, L, D, N)` in GPU High Bandwidth Memory (HBM) creates a massive memory I/O bottleneck. Tri Dao's hardware-aware implementation preserves true linear scaling on real GPUs by:

- Loading compact inputs $x, \Delta$ of shape `(B, L, D)` and $\mathbf{B}, \mathbf{C}$ of shape `(B, L, N)` from HBM into fast on-chip **GPU SRAM**.
    
- Expanding $(\overline{\mathbf{A}}_t, \overline{\mathbf{B}}_t)$ and executing the parallel associative scan over the `(B, L, D, N)` state entirely inside SRAM.
    
- Projecting back via $\mathbf{C}_t$ to `(B, L, D)` before writing output $y$ to HBM—never writing the intermediate `(B, L, D, N)` states to HBM.
.
##### 4.2 An example of Blelloch Algorithm
To see how the Blelloch parallel associative scan works in Mamba (S6), let's trace a concrete sequence of length **$L = 4$** for a single channel and single latent state ($D = 1, N = 1$, so all variables are simple scalars).
###### 4.2.1 Setup: The Recurrence and Associative Operator
At each timestep $t \in \{0, 1, 2, 3\}$, we want to compute:

$$h_t = a_t h_{t-1} + b_t$$

where $a_t = \overline{\mathbf{A}}_t$ (the decay factor) and $b_t = \overline{\mathbf{B}}_t x_t$ (the new input contribution), with initial state $h_{-1} = 0$.

**Concrete Numbers for $L = 4$**

Suppose our 4 tokens produce the following $(a_t, b_t)$ pairs:

- **$t=0$:** $e_0 = (a_0, b_0) = (0.5, \; 2)$
    
- **$t=1$:** $e_1 = (a_1, b_1) = (0.5, \; 4)$
    
- **$t=2$:** $e_2 = (a_2, b_2) = (0.5, \; 6)$
    
- **$t=3$:** $e_3 = (a_3, b_3) = (0.5, \; 8)$
    
**Sequential Ground Truth (What we want to match)**

- $h_0 = 0.5(0) + 2 = \mathbf{2}$
    
- $h_1 = 0.5(2) + 4 = \mathbf{5}$
    
- $h_2 = 0.5(5) + 6 = \mathbf{8.5}$
    
- $h_3 = 0.5(8.5) + 8 = \mathbf{12.25}$

 **The Associative Operator** $\bullet$

Recall how two consecutive transitions $(a_{\text{left}}, b_{\text{left}})$ and $(a_{\text{right}}, b_{\text{right}})$ merge:

$$(a_{\text{left}}, b_{\text{left}}) \bullet (a_{\text{right}}, b_{\text{right}}) = \left(a_{\text{right}} \cdot a_{\text{left}}, \;\; a_{\text{right}} \cdot b_{\text{left}} + b_{\text{right}}\right)$$

- The **identity element** (no decay, no input added) is $I = (1, \; 0)$.

###### 4.2.2 Pass 1: Up-Sweep (Reduce Pass)

We build a binary tree bottom-up, combining adjacent pairs in parallel and storing the combined result in the right-hand slot of each pair.

**Step 1** (Stride = 1): Combine $(t=0, 1)$ and $(t=2, 3)$ in parallel

- **Slot 1** $\leftarrow e_0 \bullet e_1 = (0.5, 2) \bullet (0.5, 4) = (0.5 \times 0.5, \; 0.5 \times 2 + 4) = \mathbf{(0.25, \; 5)}$
    
- **Slot 3** $\leftarrow e_2 \bullet e_3 = (0.5, 6) \bullet (0.5, 8) = (0.5 \times 0.5, \; 0.5 \times 6 + 8) = \mathbf{(0.25, \; 11)}$
    

| **Index** | **t=0**    | **t=1**         | **t=2**    | **t=3**          |
| --------- | ---------- | --------------- | ---------- | ---------------- |
| **State** | $(0.5, 2)$ | **$(0.25, 5)$** | $(0.5, 6)$ | **$(0.25, 11)$** |
|           |            |                 |            |                  |

**Step 2** (Stride = 2): Combine $(t=1, 3)$

- **Slot 3** $\leftarrow \text{Slot } 1 \bullet \text{Slot } 3 = (0.25, 5) \bullet (0.25, 11) = (0.25 \times 0.25, \; 0.25 \times 5 + 11) = \mathbf{(0.0625, \; 12.25)}$
    

|**Index**|**t=0**|**t=1**|**t=2**|**t=3**|
|---|---|---|---|---|
|**State**|$(0.5, 2)$|$(0.25, 5)$|$(0.5, 6)$|**$(0.0625, 12.25)$**|

Notice that **Slot 3 already holds the final answer for $t=3$** ($b = 12.25$), and **Slot 1 holds the final answer for $t=1$** ($b = 5$). Now we need the down-sweep to propagate prefixes into the remaining slots ($t=0$ and $t=2$) and align every index.

###### 4.2.3 Pass 2: Down-Sweep Pass

The standard Blelloch down-sweep computes an **exclusive scan** (the prefix strictly _before_ index $t$). At each node:

1. The **left child** receives the parent's value unchanged.
    
2. The **right child** receives $(\text{parent's value}) \bullet (\text{left child's old value from Up-Sweep})$.
    

First, we replace the root (**Slot 3**) with the identity element $I = (1, 0)$:

|**Index**|**t=0**|**t=1**|**t=2**|**t=3**|
|---|---|---|---|---|
|**Init Root**|$(0.5, 2)$|$(0.25, 5)$|$(0.5, 6)$|**$(1, 0)$** _(Identity)_|

**Step 1** (Stride = 2): Split root $(t=3)$ into children $(t=1, 3)$

- **Left child (Slot 1)** $\leftarrow \text{Parent (Slot 3)} = \mathbf{(1, \; 0)}$
    
- **Right child (Slot 3)** $\leftarrow \text{Parent (Slot 3)} \bullet \text{Old Slot 1} = (1, 0) \bullet (0.25, 5) = \mathbf{(0.25, \; 5)}$
    

|**Index**|**t=0**|**t=1**|**t=2**|**t=3**|
|---|---|---|---|---|
|**State**|$(0.5, 2)$|**$(1, 0)$**|$(0.5, 6)$|**$(0.25, 5)$**|

**Step 2** (Stride = 1): Split $(t=1) \to (t=0, 1)$ and $(t=3) \to (t=2, 3)$ in parallel

- **Left pair $(t=0, 1)$:**
    
    - **Left child (Slot 0)** $\leftarrow \text{Parent (Slot 1)} = \mathbf{(1, \; 0)}$
        
    - **Right child (Slot 1)** $\leftarrow \text{Parent (Slot 1)} \bullet \text{Old Slot 0} = (1, 0) \bullet (0.5, 2) = \mathbf{(0.5, \; 2)}$
        
- **Right pair $(t=2, 3)$:**
    
    - **Left child (Slot 2)** $\leftarrow \text{Parent (Slot 3)} = \mathbf{(0.25, \; 5)}$
        
    - **Right child (Slot 3)** $\leftarrow \text{Parent (Slot 3)} \bullet \text{Old Slot 2} = (0.25, 5) \bullet (0.5, 6) = (0.5 \times 0.25, \; 0.5 \times 5 + 6) = \mathbf{(0.125, \; 8.5)}$
        

|**Index**|**t=0**|**t=1**|**t=2**|**t=3**|
|---|---|---|---|---|
|**Exclusive Prefix**|**$(1, 0)$**|**$(0.5, 2)$**|**$(0.25, 5)$**|**$(0.125, 8.5)$**|
###### 4.2.4 Final Step: Convert Exclusive Scan to Inclusive Scan ($h_t$)

Each slot now holds the exact cumulative state $h_{t-1}$ entering timestep $t$. Applying each token's own original $e_t = (a_t, b_t)$ in parallel across all 4 slots gives the final hidden states $h_t$:

- **$t=0$:** $(1, 0) \bullet (0.5, 2) = (0.5, \; \mathbf{2}) \implies h_0 = \mathbf{2}$
    
- **$t=1$:** $(0.5, 2) \bullet (0.5, 4) = (0.25, \; 0.5(2)+4) \implies h_1 = \mathbf{5}$
    
- **$t=2$:** $(0.25, 5) \bullet (0.5, 6) = (0.125, \; 0.5(5)+6) \implies h_2 = \mathbf{8.5}$
    
- **$t=3$:** $(0.125, 8.5) \bullet (0.5, 8) = (0.0625, \; 0.5(8.5)+8) \implies h_3 = \mathbf{12.25}$
    

Every value matches the sequential ground truth $[2, \; 5, \; 8.5, \; 12.25]$, while performing only $2 \log_2(4) = 4$ parallel tree steps and $O(L)$ total operations.

##### 4.3 Mamba combines the attention with MLP
In a standard Transformer, every layer alternates between **two separate blocks**:

1. **Attention block** (handles **sequence mixing** — letting tokens exchange information across time $L$).
    
2. **Gated MLP / SwiGLU block** (handles **channel mixing** — expanding the dimension $D \to D_{\text{in}}$, applying a multiplicative gate $\text{SiLU}(z) \odot x$, and projecting back $D_{\text{in}} \to D$).
    

Mamba says it "combines" these into **one homogeneous block** because it fuses the **sequence mixer (SSM)** directly inside the **gated MLP structure**—removing the need for a separate MLP sublayer after the SSM.

**Side-by-Side Comparison**

|**Component Role**|**Transformer (2 Separate Sublayers)**|**Mamba (1 Fused Block)**|
|---|---|---|
|**Expand + Gate Split**|Gated MLP: $x_{\text{mlp}}, z = \text{Split}(W_{\text{up}} x)$|`in_proj`: `u, z = xz.chunk(2, dim=-1)` ($D \to 2 D_{\text{in}}$)|
|**Sequence Mixing** _(across time $L$)_|**Self-Attention** (separate block before the MLP)|**Conv1D + Selective SSM (S6)** (placed _inside_ the `u` branch)|
|**Non-linear Gating**|`SiLU(z) * x_mlp`|`SiLU(z) * y_ssm`|
|**Compress Back to $D$**|`W_down(...)` ($D_{\text{in}} \to D$)|`out_proj(...)` ($D_{\text{in}} \to D$)|

**Why It Looks Like a SwiGLU MLP with an SSM Inside**

Look at the exact dataflow of a modern **SwiGLU MLP** (used in LLaMA) versus a **Mamba block**:

- **SwiGLU MLP:**
    
    $$\text{Out} = W_{\text{down}}\Big( \underbrace{W_{\text{val}} x}_{\text{value branch}} \;\odot\; \underbrace{\text{SiLU}(W_{\text{gate}} x)}_{\text{gate branch}} \Big)$$
    
- **Mamba Block:**
    
    $$\text{Out} = W_{\text{out}}\Big( \underbrace{\text{SSM}\big(\text{SiLU}(\text{Conv1d}(W_u x))\big)}_{\text{value branch + sequence mixing!}} \;\odot\; \underbrace{\text{SiLU}(W_z x)}_{\text{gate branch}} \Big)$$
    

**Key Architectural Consequence**

- In a Transformer, a block is:
    
    $$x \leftarrow x + \text{Attention}(\text{Norm}(x))$$
    
    $$x \leftarrow x + \text{MLP}(\text{Norm}(x))$$
    
    Every layer has **two** residual connections and **two** layer norms.
    
- In Mamba, by placing the **Selective SSM (the replacement for Attention)** directly inside the left branch of the **SwiGLU-style gated MLP**, the entire layer collapses into **one** uniform block:
    
    $$x \leftarrow x + \text{Mamba}(\text{Norm}(x))$$
    
    _(To keep the parameter count roughly matched to a Transformer layer, Mamba simply stacks 2× as many of these simpler blocks with expansion factor $E=2$.)_
