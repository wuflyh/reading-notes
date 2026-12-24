---
title: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture
date: 2026-12-23T11:37:03-08:00
tags:
  - JEPA
  - Embedding
  - Vit
categories:
  - Computer Vision
math: true
draft: false
meta:
  authors:
    - Mahmoud Assran et al.
  venue: ICCV
  url: https://arxiv.org/abs/2301.08243
  year: 2023
  month: 4
  rating: 4
---
{{< paper >}}

## 1. Summary
**I-JEPA** introduces a non-generative self-supervised learning method that learns semantic visual representations **without hand-crafted view augmentations** (e.g., color jitter, random cropping/scaling).

![](3-architectures.png)

Existing vision SSL falls into two camps:

- **Invariance-based JEAs (DINO, iBOT, SimCLR):** Learn high-level semantic features by forcing embeddings of augmented views to match, but rely on strong, modality-specific augmentation priors that can hurt low-level/dense tasks.
    
- **Generative / Masked Denoising (MAE, BEiT):** Avoid view augmentations by reconstructing masked pixels or tokens, which generalizes well across modalities but wastes capacity on low-level pixel details—resulting in weaker off-the-shelf (linear-probe) semantic features.
    
- **I-JEPA's middle ground:** Like MAE, it masks a single image; unlike MAE, it predicts **in abstract representation space** rather than pixel space, letting the model discard unpredictable low-level details and focus on semantic structure.

I-JEPA converges faster than pixel reconstruction methods and learns representations of a high semantic level. In contrast to view-invariance based methods, I-JEPA highlights a path for learning general representations with joint-embedding architectures, without relying on hand-crafted view augmentations.

## 2. Method

![](I-JEPA.png)
I-JEPA uses three Vision Transformers (ViTs) with no `[cls]` token (global representations are average-pooled patch outputs):

- **Context encoder ($f_\theta$):** Standard ViT that processes _only_ the visible context patches $x$ to produce $s_x = \{s_{x_j}\}_{j \in B_x}$.
    
- **Target encoder ($f_{\bar{\theta}}$):** Same architecture as $f_\theta$, initialized identically, and updated solely via an **Exponential Moving Average (EMA)** of $\theta$ (momentum linearly annealed from `0.996` to `1.0`) to prevent representation collapse.
    
- **Predictor ($g_\phi$):** A lightweight, narrow ViT (embedding dimension fixed to `384` as a bottleneck; depth `6` for ViT-B, `12` for ViT-L/H, `16` for ViT-G). For each target block $i$, it takes the context embeddings $s_x$ plus learnable mask tokens with positional embeddings $\{m_j\}_{j \in B_i}$ indicating where to predict, outputting $\hat{s}_y(i) = g_\phi(s_x, \{m_j\}_{j \in B_i})$.
    
- **Loss:** Simple average $L_2$ distance in representation space across the $M$ target blocks:
    
    $$\mathcal{L} = \frac{1}{M} \sum_{i=1}^{M} \sum_{j \in B_i} \Vert{}\hat{s}_{y_j} - s_{y_j}\Vert{}_2^2$$
    
    Only $\theta$ and $\phi$ receive gradients (via AdamW, batch size `2048`, weight decay linearly increased `0.04 → 0.4`).
    
The authors argue that making the prediction task semantic depends heavily on masking:

- **Targets:** Sample $M = 4$ (possibly overlapping) blocks with scale `(0.15, 0.2)` and aspect ratio `(0.75, 1.5)`. Crucially, these are masked **at the output of the target encoder** (after $f_{\bar{\theta}}$ sees the full image), so target embeddings carry full contextual semantics.
    
- **Context:** Sample 1 large block with scale `(0.85, 1.0)` and unit aspect ratio, then **remove any patches overlapping with the 4 target blocks**. In practice, this leaves a sparse (~25% of patches on average) but spatially distributed context.

## 3. Code

```python
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Core Transformer Building Blocks
# ---------------------------------------------------------------------------

def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    """2D sinusoidal positional embeddings of shape [1, grid_size**2, embed_dim]."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w goes first
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])

    def get_1d_sincos(dim: int, pos: np.ndarray) -> np.ndarray:
        omega = np.arange(dim // 2, dtype=np.float32)
        omega = 1.0 / (10000 ** (omega / (dim / 2.0)))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    emb_h = get_1d_sincos(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos(embed_dim // 2, grid[1])
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)
    return torch.from_numpy(pos_embed).float().unsqueeze(0)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, N, D]
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12, qkv_bias: bool = True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


def gather_tokens(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather patch tokens [B, N, D] using index tensor [B, K] -> [B, K, D]."""
    D = x.size(-1)
    idx = indices.unsqueeze(-1).expand(-1, -1, D)
    return torch.gather(x, dim=1, index=idx)


# ---------------------------------------------------------------------------
# 2. Vision Transformer Encoder (No [cls] token)
# ---------------------------------------------------------------------------

class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches
        self.embed_dim = embed_dim

        pos_embed = get_2d_sincos_pos_embed(embed_dim, self.grid_size)
        self.register_buffer("pos_embed", pos_embed, persistent=False)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, mask_indices: torch.Tensor | None = None) -> torch.Tensor:
        """
        If mask_indices [B, N_ctx] is provided (context encoder), keep ONLY those patches.
        If mask_indices is None (target encoder), process ALL N patches.
        """
        x = self.patch_embed(x) + self.pos_embed  # [B, N, D]
        if mask_indices is not None:
            x = gather_tokens(x, mask_indices)    # [B, N_ctx, D]
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# 3. Lightweight Narrow Predictor
# ---------------------------------------------------------------------------

class IJEPAPredictor(nn.Module):
    def __init__(
        self,
        num_patches: int,
        encoder_embed_dim: int = 768,
        predictor_embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.grid_size = int(math.sqrt(num_patches))
        self.predictor_embed = nn.Linear(encoder_embed_dim, predictor_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        pos_embed = get_2d_sincos_pos_embed(predictor_embed_dim, self.grid_size)
        self.register_buffer("predictor_pos_embed", pos_embed, persistent=False)

        self.blocks = nn.ModuleList([
            TransformerBlock(predictor_embed_dim, num_heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(predictor_embed_dim, eps=1e-6)
        self.predictor_proj = nn.Linear(predictor_embed_dim, encoder_embed_dim, bias=True)

    def forward(
        self,
        context_emb: torch.Tensor,      # [B, N_ctx, D_enc]
        context_indices: torch.Tensor,  # [B, N_ctx]
        target_indices: torch.Tensor,   # [B, K]
    ) -> torch.Tensor:
        B, N_ctx, _ = context_emb.shape
        K = target_indices.size(1)

        # Project context embeddings down to predictor width + add positional embeddings
        x_ctx = self.predictor_embed(context_emb)  # [B, N_ctx, D_pred]
        ctx_pos = gather_tokens(self.predictor_pos_embed.expand(B, -1, -1), context_indices)
        x_ctx = x_ctx + ctx_pos

        # Build target mask tokens: shared learnable vector + target positional embeddings
        tgt_pos = gather_tokens(self.predictor_pos_embed.expand(B, -1, -1), target_indices)
        mask_tokens = self.mask_token.expand(B, K, -1) + tgt_pos  # [B, K, D_pred]

        # Concatenate context and target mask tokens, run through predictor ViT
        x = torch.cat([x_ctx, mask_tokens], dim=1)  # [B, N_ctx + K, D_pred]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # Slice out only the last K tokens (target predictions) and project back to D_enc
        pred = x[:, N_ctx:, :]
        return self.predictor_proj(pred)  # [B, K, D_enc]


# ---------------------------------------------------------------------------
# 4. Multi-Block Mask Sampler (Dynamic Batch-Aligned)
# ---------------------------------------------------------------------------

class MultiBlockMaskCollator:
    """
    Samples M target blocks (scale 0.15-0.2, aspect ratio 0.75-1.5) and
    1 context block (scale 0.85-1.0, aspect ratio 1.0) per batch, removing any
    context patches that overlap with target blocks.
    All context masks and all target masks share identical lengths within a batch.
    """
    def __init__(
        self,
        grid_size: int = 14,
        num_targets: int = 4,
        target_scale: tuple[float, float] = (0.15, 0.2),
        target_aspect_ratio: tuple[float, float] = (0.75, 1.5),
        context_scale: tuple[float, float] = (0.85, 1.0),
        context_aspect_ratio: tuple[float, float] = (1.0, 1.0),
        min_keep: int = 10,
    ):
        self.height = grid_size
        self.width = grid_size
        self.num_targets = num_targets
        self.target_scale = target_scale
        self.target_ar = target_aspect_ratio
        self.context_scale = context_scale
        self.context_ar = context_aspect_ratio
        self.min_keep = min_keep

    def _sample_block_size(self, scale_range, ar_range) -> tuple[int, int]:
        scale = np.random.uniform(*scale_range)
        ar = np.random.uniform(*ar_range)
        area = self.height * self.width * scale
        h = int(round(math.sqrt(area / ar)))
        w = int(round(math.sqrt(area * ar)))
        h = max(1, min(h, self.height))
        w = max(1, min(w, self.width))
        return h, w

    def _sample_block_indices(self, h: int, w: int) -> np.ndarray:
        top = np.random.randint(0, self.height - h + 1)
        left = np.random.randint(0, self.width - w + 1)
        mask = np.zeros((self.height, self.width), dtype=bool)
        mask[top:top + h, left:left + w] = True
        return np.flatnonzero(mask.reshape(-1))

    def __call__(self, batch_size: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # Shared block dimensions for vectorized batching on GPU
        tgt_h, tgt_w = self._sample_block_size(self.target_scale, self.target_ar)
        ctx_h, ctx_w = self._sample_block_size(self.context_scale, self.context_ar)

        batch_ctx = []
        batch_tgts = [[] for _ in range(self.num_targets)]
        min_ctx_len = self.height * self.width

        for _ in range(batch_size):
            tgt_masks = []
            tgt_union = set()
            for m in range(self.num_targets):
                idx = self._sample_block_indices(tgt_h, tgt_w)
                tgt_masks.append(idx)
                tgt_union.update(idx.tolist())
                batch_tgts[m].append(idx)

            # Sample context block and remove any patches overlapping with target blocks
            ctx_idx = self._sample_block_indices(ctx_h, ctx_w)
            ctx_keep = np.array([i for i in ctx_idx if i not in tgt_union], dtype=np.int64)
            if len(ctx_keep) < self.min_keep:
                # Fallback if overlap removed too much
                all_idx = np.arange(self.height * self.width, dtype=np.int64)
                ctx_keep = np.setdiff1d(all_idx, np.fromiter(tgt_union, dtype=np.int64))
                if len(ctx_keep) == 0:
                    ctx_keep = ctx_idx[:self.min_keep]

            min_ctx_len = min(min_ctx_len, len(ctx_keep))
            batch_ctx.append(ctx_keep)

        # Truncate context masks to the shared min length across the batch
        ctx_tensor = torch.tensor(
            np.stack([c[:min_ctx_len] for c in batch_ctx]), dtype=torch.long
        )
        tgt_tensors = [
            torch.tensor(np.stack(batch_tgts[m]), dtype=torch.long)
            for m in range(self.num_targets)
        ]
        return ctx_tensor, tgt_tensors


# ---------------------------------------------------------------------------
# 5. Full I-JEPA Model
# ---------------------------------------------------------------------------

class IJEPA(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        embed_dim=768,       # ViT-B: 768, ViT-L: 1024, ViT-H: 1280
        depth=12,            # ViT-B: 12,  ViT-L: 24,   ViT-H: 32
        num_heads=12,        # ViT-B: 12,  ViT-L: 16,   ViT-H: 16
        predictor_dim=384,   # Fixed bottleneck width from paper
        predictor_depth=6,   # ViT-B: 6,   ViT-L/H: 12, ViT-G: 16
    ):
        super().__init__()
        self.context_encoder = VisionTransformer(
            img_size=img_size, patch_size=patch_size,
            embed_dim=embed_dim, depth=depth, num_heads=num_heads,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.predictor = IJEPAPredictor(
            num_patches=self.context_encoder.num_patches,
            encoder_embed_dim=embed_dim,
            predictor_embed_dim=predictor_dim,
            depth=predictor_depth,
            num_heads=num_heads,
        )

    @torch.no_grad()
    def update_target_encoder(self, momentum: float):
        """EMA update: theta_bar <- m * theta_bar + (1 - m) * theta."""
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(momentum).add_((1.0 - momentum) * p_ctx.data)

    def forward(
        self,
        images: torch.Tensor,                # [B, 3, H, W]
        context_indices: torch.Tensor,       # [B, N_ctx]
        target_indices_list: list[torch.Tensor],  # M tensors of shape [B, K]
    ) -> torch.Tensor:
        # 1. Target encoder processes the FULL unmasked image (no grad)
        with torch.no_grad():
            full_target_emb = self.target_encoder(images)  # [B, N, D]
            full_target_emb = F.layer_norm(full_target_emb, (full_target_emb.size(-1),))

        # 2. Context encoder processes ONLY the visible context patches
        context_emb = self.context_encoder(images, mask_indices=context_indices)  # [B, N_ctx, D]

        # 3. Predict each target block and average L2 loss
        loss = 0.0
        for tgt_idx in target_indices_list:
            tgt_emb = gather_tokens(full_target_emb, tgt_idx)  # [B, K, D]
            pred_emb = self.predictor(context_emb, context_indices, tgt_idx)  # [B, K, D]
            loss = loss + F.smooth_l1_loss(pred_emb, tgt_emb)  # or F.mse_loss(pred_emb, tgt_emb)

        return loss / len(target_indices_list)


# ---------------------------------------------------------------------------
# 6. Minimal Training Step Example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, C, H, W = 4, 3, 224, 224

    model = IJEPA(
        img_size=224, patch_size=16,
        embed_dim=768, depth=12, num_heads=12,
        predictor_dim=384, predictor_depth=6,
    ).to(device)

    collator = MultiBlockMaskCollator(grid_size=224 // 16, num_targets=4)
    optimizer = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
        lr=1e-3, weight_decay=0.04,
    )

    # Dummy batch
    images = torch.randn(B, C, H, W, device=device)
    ctx_idx, tgt_idx_list = collator(B)
    ctx_idx = ctx_idx.to(device)
    tgt_idx_list = [t.to(device) for t in tgt_idx_list]

    # Forward + backward
    loss = model(images, ctx_idx, tgt_idx_list)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # EMA update (paper linearly schedules momentum from 0.996 -> 1.0)
    model.update_target_encoder(momentum=0.996)

    print(f"Context shape: {ctx_idx.shape}, Target block shape: {tgt_idx_list[0].shape}")
    print(f"Loss: {loss.item():.4f}")
```
##### 1. Core Building Blocks & `gather_tokens`

- **Line13-29: `get_2d_sincos_pos_embed`**: Builds fixed 2D sinusoidal positional embeddings of shape `[1, N, D]` (half the channels encode height, half encode width). They are registered as non-learnable buffers (`persistent=False`).
    
- **Line 32-43: `PatchEmbed`**: Uses a single `Conv2d` with `kernel_size=stride=patch_size` to slice `[B, C, H, W]` images into non-overlapping patches and project them directly to `[B, N, D]`.
    
- **Line 92-96: `gather_tokens(x, indices)`**: The core masking primitive used throughout the code. Given `[B, N, D]` tokens and `[B, K]` patch indices, `torch.gather` extracts only the selected tokens into `[B, K, D]` without multiplying by a binary mask or keeping dummy zero tokens.
##### 2. `VisionTransformer` (Shared by Context & Target Encoders)

One class serves both encoders, controlled by whether `mask_indices` is passed:

- **No `[cls]` token**: Only patch tokens flow through the transformer blocks, matching the paper (downstream eval uses average pooling).
    
- **Line 143: Target Encoder (`mask_indices=None`)**: Receives the full unmasked image `[B, C, H, W]`, patchifies it into `[B, N, D]`, adds `pos_embed`, and runs all $N$ tokens through self-attention. Because it sees the entire image, its output patch embeddings carry global context.
    
- **Line 144-145: Context Encoder (`mask_indices=context_indices`)**: Immediately after adding `pos_embed`, `gather_tokens` drops all masked patches so **only the visible context tokens** `[B, N_ctx, D]` enter the transformer layers (**mask_indices** is a 2D tensor of integers (`dtype=torch.long`) with shape **`[B, N_ctx]`**, Each row corresponds to one image in the batch, and the integers inside that row are the **1D row-major patch indices** (ranging from `0` to `N - 1`) that are **kept** (visible) and fed into the context encoder. **tgt_idx** is similar with shape [B, K]). This is where most of the compute savings come from.

- **Line 194-196:  target mask tokens**: **`self.mask_token`** — a **single shared learnable vector** of shape `[1, 1, D_pred]`. It carries no pixel or location information; it simply signals _"predict the embedding at this slot."_ It is initialized randomly (`trunc_normal_`) and updated by backpropagation. **`tgt_pos`** — the predictor's 2D sinusoidal positional embeddings gathered at `target_indices` (shape `[B, K, D_pred]`). This tells the predictor the exact `(row, col)` grid coordinate of each patch it needs to predict. After adding `tgt_pos`, **`mask_tokens`** is now **unique** because each  K position carries its own `(row, col)` positional embedding.
##### 3. (Line 213-295) `MultiBlockMaskCollator`

This implements the dynamic masking strategy on the fly per batch:

1. **Shared block sizes**: For a given batch, it samples one `(tgt_h, tgt_w)` (scale `0.15–0.2`, aspect ratio `0.75–1.5`) and one `(ctx_h, ctx_w)` (scale `0.85–1.0`, aspect ratio `1.0`). Sharing those dimensions across the batch keeps every target mask at the exact same length $K$.
    
2. **Per-image positions**: For each image in the batch, it randomly places $M=4$ **(line 268-272)** target blocks and 1 context block **(line 275)**, then strips out **(line 276)** any context patch indices that overlap with the union of the 4 target blocks (`tgt_union`).
    
3. **Batch alignment**: Because overlap varies per image, `ctx_keep` can differ in length across the batch. Truncating to `min_ctx_len` guarantees a rectangular tensor `[B, N_ctx]` with no padding tokens needed.
##### 4. `IJEPAPredictor` (The Narrow Bottleneck)

The predictor's job is to map context embeddings into target embeddings at specified spatial locations:

1. **Line 189-192: Down-projection**: `self.predictor_embed` maps `context_emb` from `D_enc` (e.g., `768`) down to the narrow bottleneck `D_pred = 384`, then adds the predictor's own 2D positional embeddings at `context_indices`.
    
2. **Line 194-196: Mask tokens**: A single learnable parameter `self.mask_token` of shape `[1, 1, 384]` is expanded to `[B, K, 384]` and added to the predictor's positional embeddings at `target_indices`. This tells the predictor _where_ to predict without leaking _what_ is there.
    
3. **Line 198-202: Joint self-attention**: `torch.cat([x_ctx, mask_tokens], dim=1)` forms `[B, N_ctx + K, 384]`. Running this through the predictor's transformer layers lets the mask tokens attend to the context tokens and to each other.
    
4. **Line 204-206: Slice & up-project**: `x[:, N_ctx:, :]` discards the context positions and keeps only the $K$ predicted target tokens, then `self.predictor_proj` maps them back from `384` up to `D_enc` so they match the target encoder's shape `[B, K, D_enc]`.
##### 5. `IJEPA.forward` & EMA Update

The forward pass ties everything together in three lines of logic:

1. **Line 342-345: Target branch (no grad)**: Runs `self.target_encoder(images)` on the full image and applies `F.layer_norm` across the feature dimension to stabilize target scale, keeping all $N$ patch embeddings in `full_target_emb` (`[B, N, D]`).
    
2. **Line 347-348: Context branch**: Runs `self.context_encoder(images, mask_indices=context_indices)` on only the visible patches (`[B, N_ctx, D]`).
    
3. **Line 352-355: Multi-target loss**: Loops over the $M$ target blocks. For each block, it gathers the ground-truth `tgt_emb` (`[B, K, D]`) from the target encoder's output, runs `self.predictor` to produce `pred_emb` (`[B, K, D]`), and accumulates the loss (averaged over $M$).
    
    _(Note: the example uses `F.smooth_l1_loss`, while the paper writes $L_2$ / `F.mse_loss`—both work cleanly once targets are layer-normalized.)_
    
1. **Line 393: Collapse prevention (`update_target_encoder`)**: Because `target_encoder` has `requires_grad = False`, gradients only update `context_encoder` and `predictor`. After each `optimizer.step()`, `p_tgt` is updated via exponential moving average:
    
    $$\bar{\theta} \leftarrow m \cdot \bar{\theta} + (1 - m) \cdot \theta$$
    
    with $m$ linearly annealed from `0.996` to `1.0` over training.
##### One Quick Caveat on the Minimal Example

In the `__main__` block, the M=4M=4M=4 target blocks are processed in a Python `for` loop (`for tgt_idx in target_indices_list:`). For full-scale training, you can concatenate or batch the MMM target calls so all 4 target predictions run in parallel on the GPU.

![](I-JEPA-Model.png)
## 4. Personal Insights
##### 4.1 How is IJEPA model used after training?
After pretraining finishes, both the **predictor** ($g_\phi$) and the **context encoder** ($f_\theta$) are discarded (or rather, the **target encoder** $f_{\bar{\theta}}$ is kept as the frozen image encoder, since it is the smooth EMA version of the context encoder).

Given a new image `x` of shape `[B, 3, H, W]` at downstream time, **no masking is applied**:

1. **Full Image In:** The entire image goes through the frozen **target encoder** $f_{\bar{\theta}}$ (`mask_indices=None`), producing a sequence of patch embeddings of shape **`[B, N, D_enc]`** (for example, `[B, 196, 768]` for ViT-B/16 on a $224 \times 224$ image, or `[B, 256, 1280]` for ViT-H/14).
    
2. **Global Average Pooling:** Because I-JEPA has no `[cls]` token, the paper **averages across all $N$ patch tokens** (`mean(dim=1)`), producing a single 1D vector of shape **`[B, D_enc]`** for the image:
    
    $$z = \frac{1}{N} \sum_{j=1}^{N} s_{y_j} \in \mathbb{R}^{D_{\text{enc}}}$$
How It's Used on Downstream Tasks

- **Global classification / linear probing** (e.g., ImageNet-1K, Places205, iNaturalist18, `Clevr/Count`): That pooled **`[B, D_enc]`** vector is fed directly into a linear classifier (in the I-JEPA paper, a BatchNorm layer followed by a single linear layer).
    
- **Dense / spatial tasks** (if you adapt it to segmentation, detection, or localization): You skip the average pooling and keep the full **`[B, N, D_enc]`** sequence of patch embeddings—reshaped back into a 2D feature map `[B, D_enc, H/p, W/p]` (e.g., `[B, 1280, 16, 16]`)—so every spatial location retains its local representation.

##### 4.2 High-level and Low-level vision tasks

In computer vision, the distinction comes down to **what level of abstraction** the model needs to extract from an image—**meaning and identity** versus **geometry, position, and pixel-level structure**.

High-level (Semantic) tasks ask _"What is in this image?"_ They require understanding object categories, concepts, and high-level meaning, usually while **ignoring** exact lighting, minor pose shifts, background clutter, or small pixel-level details. e.g. Image Classification, Scene Classification, Fine-grained Recognition and Image-Text Retrieval / Zero-shot Recognition

Low-level tasks ask _"Where is it, how many are there, how far away is it, or what are the local pixel/structure properties?"_ They depend on preserving **spatial layout, boundaries, scale, depth, and instance counts** rather than throwing them away. e.g. Object Counting, Depth / Distance Prediction, Semantic / Instance Segmentation, Object Detection / Localization, Optical Flow & Keypoint / Pose Estimation and mage Restoration

**Invariance-based JEAs (DINO, iBOT):** aggressively augment images (random crops, color jitter, scaling) and force both views to produce the same embedding. That teaches **strong semantics** (great for ImageNet linear probing), but it deliberately destroys information about exact position, scale, and object count—which is why DINO drops sharply on `Clevr/Dist` (`53.4%` vs. I-JEPA's `72.4%`).

**Pixel-reconstruction methods (MAE):** preserve exact **low-level geometry** (`Clevr/Count` `90.5%`, `Clevr/Dist` `72.4%`), but spend capacity on unpredictable pixel textures, leading to weaker off-the-shelf semantic features.

**I-JEPA:** predicts masked blocks in **representation space** rather than pixel space and skips view augmentations—so it keeps high-level semantics _without_ discarding local structure like object pose, count, and distance

##### 4.3 Vision Transformer (ViT)

A Vision Transformer (ViT) is architecturally the same **encoder-only Transformer** family as BERT:

- **Bidirectional self-attention:** Unlike a GPT-style decoder (which uses a causal mask so tokens can only attend to earlier tokens), every patch token in a ViT can attend to **every other patch token** in the sequence simultaneously.
    
- **No cross-attention:** Each layer consists solely of Multi-Head Self-Attention + an MLP (with LayerNorm and residual connections).
- 
The Three Small Differences from BERT

1. **Input tokenization:** BERT maps discrete word/subword IDs through an embedding lookup table. ViT slices an image into non-overlapping patches and projects each patch through a linear layer (`Conv2d` with `kernel_size = stride = patch_size`).
    
2. **Positional embeddings:** Standard BERT uses learned 1D positional embeddings. In I-JEPA specifically, the ViT uses **fixed 2D sinusoidal positional embeddings** (so tokens know both their row and column on the patch grid).
    
3. **Normalization placement & `[cls]` token:** Classic BERT uses Post-LN (LayerNorm after residual addition) and relies on a `[CLS]` token for classification. Modern ViTs—including I-JEPA—use **Pre-LN** (LayerNorm before attention/MLP), and I-JEPA drops the `[CLS]` token altogether in favor of average pooling all patch tokens at downstream evaluation time.

The loss functions could be

1. **Standard Supervised ViT** (Image Classification): **Cross-Entropy Loss** comparing the predicted class probabilities (via softmax) against the ground-truth class label.
2. **I-JEPA** (Self-Supervised): **Squared $L_2$ distance (MSE)** in representation space between the predictor's output and the sliced target encoder output $s_y(i)$, summed over the patches in each target block and averaged across all $M$ blocks:

    $$\mathcal{L} = \frac{1}{M} \sum_{i=1}^{M} \sum_{j \in B_i} \left\Vert{} \hat{s}_{y_j} - s_{y_j} \right\Vert{}_2^2$$

3. **MAE (Masked Autoencoder):** A lightweight ViT decoder outputs reconstructed **raw pixels** for the masked patches, trained with **MSE loss in pixel space**.
4. **CLIP / SigLIP (Vision-Language):** Outputs a single global image embedding `[B, D]` aligned against a text encoder's embedding using a **contrastive loss** (like InfoNCE).
5. **DINO / iBOT:** Projects the ViT output through an MLP head into a high-dimensional probability distribution over prototypes, trained with **cross-entropy loss** matching student predictions to a teacher EMA network across different augmented views.