---
title: Emerging Properties in Self-Supervised Vision Transformers
date: 2026-12-27T20:41:23-08:00
tags:
  - Vit
  - Resnet
  - DINO
  - Transformer
  - SSL
  - Distillation
  - EMA
  - CNN
categories:
  - Computer Vision
math: true
draft: false
meta:
  authors:
    - Mathilde Caron et al.
  venue: ICCV
  url: https://arxiv.org/abs/2104.14294
  year: 2021
  month: 5
  rating: 4
---
{{< paper >}}

## 1. Summary

**DINO** (_self-**di**stillation with **no** labels_), shows that applying a simple self-distillation objective to Vision Transformers (ViTs) produces two unexpected properties absent from supervised ViTs and standard ConvNets: **explicit semantic segmentation inside self-attention maps** and **strong k-NN classification features**.
## 2. Method

DINO frames self-supervised learning as **knowledge distillation**, but without a separate, pretrained teacher

![](DINO-architecture.png)

**Student & Teacher Architecture:** Both networks share the exact same backbone architecture (e.g., a ViT or ResNet) plus a 3-layer MLP projection head, but they maintain different parameter sets ($\theta_s$ and $\theta_t$).
    
**Multi-Crop Views:** Given an unlabeled image $x$, the pipeline generates differently transformed/cropped views ($x_1, x_2$) using standard augmentations (color jittering, Gaussian blur, solarization, flipping). Importantly, DINO uses **multi-crop** training: the teacher only receives **_global_ views (large crops covering most of the image),** while the student receives **both global and _local_ views (smaller crops)**. This teaches the student a "local-to-global" correspondence.
    
**Cross-Entropy Loss & Stop-Gradient:** Both outputs are converted to probability distributions using temperature-scaled softmax (**The final linear layer produces a $K$-dimensional logit vector $z = h(g_\theta(x)) \in \mathbb{R}^{K}$ which You can think of them as $K=65,536$ learnable prototypes or soft cluster assignments**). The student is trained via cross-entropy loss to match the teacher's output distribution across different views. Gradients only flow through the student; a stop-gradient (`sg`) blocks backpropagation into the teacher.
    
**Momentum Teacher (EMA):** Instead of using a fixed teacher, the teacher's weights are updated as an exponential moving average (EMA) of the student's weights after each step.
    
**Avoiding Collapse (Centering & Sharpening):** Without safeguards, self-distillation can collapse to trivial solutions (either outputting a uniform distribution or letting one dimension dominate). DINO prevents collapse on the teacher side using two simple operations:
- **Centering (subtracting an EMA of the teacher's mean output)** prevents one dimension from dominating, encouraging uniform outputs.
- **Sharpening (using a low softmax temperature $\tau_t$ for the teacher)** pushes the distribution away from uniform.    
Because centering and sharpening exert opposite forces, combining them stabilizes training without requiring batch normalization (BN) in the ViT or negative pairs (unlike contrastive methods).

## 3. Implementation

#### Pytorch code
```python
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torchvision import transforms


# ============================================================
# 1. DINO Projection Head (3-layer MLP + L2 norm + weight norm)
# ============================================================
class DINOHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int = 65536,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        norm_last_layer: bool = True,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        # Weight-normalized linear layer (no bias)
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(bottleneck_dim, out_dim, bias=False)
        )
        # Fix the weight norm scale (g) to 1.0 during training
        self.last_layer.parametrizations.weight.original0.data.fill_(1.0)
        if norm_last_layer:
            self.last_layer.parametrizations.weight.original0.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, in_dim] (the [CLS] token from ViT)
        x = self.mlp(x)                               # [N, bottleneck_dim]
        x = F.normalize(x, dim=-1, p=2)               # L2 normalize onto unit sphere
        logits = self.last_layer(x)                   # [N, out_dim]
        return logits


# ============================================================
# 2. Multi-Crop Wrapper (handles mixed 224x224 & 96x96 batches)
# ============================================================
class MultiCropWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, views: list[torch.Tensor]) -> torch.Tensor:
        """
        views: list of tensors.
          - Teacher receives [global_1, global_2], each [B, 3, 224, 224]
          - Student receives [global_1, global_2, local_1, ..., local_n]
            where local crops are [B, 3, 96, 96]
        Returns:
          - Tensor of shape [len(views) * B, out_dim]
        """
        # Group consecutive crops that share the same spatial resolution
        sizes = torch.tensor([v.shape[-1] for v in views])
        _, counts = torch.unique_consecutive(sizes, return_counts=True)
        idx_crops = torch.cumsum(counts, dim=0).tolist()

        start_idx = 0
        outputs = []
        for end_idx in idx_crops:
            # Concatenate same-resolution views along batch dim for 1 fast forward pass
            batch_chunk = torch.cat(views[start_idx:end_idx], dim=0)
            feat = self.backbone(batch_chunk)         # [chunk_len * B, in_dim]
            outputs.append(feat)
            start_idx = end_idx

        all_feats = torch.cat(outputs, dim=0)         # [len(views) * B, in_dim]
        return self.head(all_feats)                   # [len(views) * B, out_dim]


# ============================================================
# 3. DINO Loss (Cross-Entropy + Centering + Sharpening)
# ============================================================
class DINOLoss(nn.Module):
    def __init__(
        self,
        out_dim: int = 65536,
        n_global: int = 2,
        n_local: int = 8,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.n_global = n_global
        self.n_crops = n_global + n_local
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        # Center buffer (not a trainable parameter; updated via EMA)
        self.register_buffer("center", torch.zeros(1, out_dim))

    def forward(
        self, student_output: torch.Tensor, teacher_output: torch.Tensor
    ) -> torch.Tensor:
        """
        student_output: [n_crops * B, out_dim]
        teacher_output: [n_global * B, out_dim]
        """
        # Student: temperature scaling + log-softmax (chunked by view)
        student_out = student_output / self.student_temp
        student_chunks = student_out.chunk(self.n_crops)

        # Teacher: centering + sharpening + softmax (detached from autograd!)
        teacher_out = F.softmax(
            (teacher_output - self.center) / self.teacher_temp, dim=-1
        ).detach()
        teacher_chunks = teacher_out.chunk(self.n_global)

        total_loss = 0.0
        n_loss_terms = 0

        for iq, q in enumerate(teacher_chunks):
            for iv, v in enumerate(student_chunks):
                if iv == iq:
                    # Skip same-view pairing (prevent trivial copying)
                    continue
                # Cross-entropy: -sum(q * log_softmax(v))
                loss = torch.sum(-q * F.log_softmax(v, dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1

        total_loss /= n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output: torch.Tensor):
        batch_center = torch.sum(teacher_output, dim=0, keepdim=True)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(batch_center)
            batch_center = batch_center / (len(teacher_output) * dist.get_world_size())
        else:
            batch_center = batch_center / len(teacher_output)

        # EMA update of center
        self.center = self.center * self.center_momentum + batch_center * (
            1.0 - self.center_momentum
        )


# ============================================================
# 4. Data Augmentation (2 Global + N Local Views)
# ============================================================
class DataAugmentationDINO:
    def __init__(self, n_local: int = 8):
        flip_and_color_jitter = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8
            ),
            transforms.RandomGrayscale(p=0.2),
        ])
        normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

        # Global view 1: always Gaussian blur
        self.global_transfo1 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=3),
            flip_and_color_jitter,
            transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
            normalize,
        ])
        # Global view 2: infrequent blur + solarization
        self.global_transfo2 = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.4, 1.0), interpolation=3),
            flip_and_color_jitter,
            transforms.RandomApply([transforms.GaussianBlur(23, (0.1, 2.0))], p=0.1),
            transforms.RandomSolarize(threshold=128, p=0.2),
            normalize,
        ])
        # Local views: smaller crops at 96x96
        self.n_local = n_local
        self.local_transfo = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=(0.05, 0.4), interpolation=3),
            flip_and_color_jitter,
            transforms.RandomApply([transforms.GaussianBlur(11, (0.1, 2.0))], p=0.5),
            normalize,
        ])

    def __call__(self, image) -> list[torch.Tensor]:
        crops = [self.global_transfo1(image), self.global_transfo2(image)]
        for _ in range(self.n_local):
            crops.append(self.local_transfo(image))
        return crops


# ============================================================
# 5. Training Loop Skeleton
# ============================================================
def train_one_epoch(
    student: nn.Module,
    teacher: nn.Module,
    dino_loss: DINOLoss,
    data_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    momentum: float = 0.996,
):
    student.train()
    # Teacher has no gradients; updated strictly via EMA
    for p in teacher.parameters():
        p.requires_grad = False

    for images, _ in data_loader:
        # images is a list of (2 + n_local) tensors
        images = [im.to(device, non_blocking=True) for im in images]

        # 1. Forward passes
        with torch.no_grad():
            teacher_output = teacher(images[:2])   # Only the 2 global views
        student_output = student(images)           # All (2 + n_local) views

        # 2. Compute DINO cross-entropy loss
        loss = dino_loss(student_output, teacher_output)

        # 3. Backprop & update STUDENT only
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=3.0)
        optimizer.step()

        # 4. EMA update for TEACHER weights
        with torch.no_grad():
            for param_s, param_t in zip(student.parameters(), teacher.parameters()):
                param_t.data.mul_(momentum).add_((1.0 - momentum) * param_s.detach().data)
```

##### A. Why `MultiCropWrapper` groups by resolution (Line 46-79)

You cannot call `torch.cat()` on a $224 \times 224$ global view and a $96 \times 96$ local view in the same tensor. `MultiCropWrapper` uses `torch.unique_consecutive` on the spatial sizes so that:

1. Both global views (`2 * B` images of $224 \times 224$) run in a single batched ViT pass.
    
2. All 8 local views (`8 * B` images of $96 \times 96$) run in a second batched ViT pass.
    
3. The resulting `[CLS]` embeddings are concatenated along the batch dimension before passing through `DINOHead` once.
    
_(Your ViT backbone must also support **positional embedding interpolation** whenever input resolution differs from $224 \times 224$—standard implementations like `timm` or the official `facebookresearch/dino` ViT do this automatically using bicubic interpolation.)_

##### B. Tensor Shapes & View Pairing in `DINOLoss`(Line 82-136)

With batch size $B$, `n_global = 2`, `n_local = 8`, n_crops =  n_global + n_local, and `out_dim = 65536`:

- `teacher_output` has shape `[2 * B, 65536]`, chunked into `q0` (global 1) and `q1` (global 2).
    
- `student_output` has shape `[10 * B, 65536]`, chunked into `v0, v1` (globals) and `v2..v9` (locals).
    
- The nested loop **(line 124-132)** computes cross-entropy for every pair where `iv != iq`, yielding $2 \times (1 + 8) = 18$ loss terms averaged together.
    
- Notice **`.detach()`** **(line 116-118)** on `teacher_out` and **`torch.no_grad()`** **(line 138)** around the teacher forward pass—both enforce the stop-gradient (`sg`) so gradients never flow into $\theta_t$.
##### C. `center` is updated _after_ computing the loss (Line 138-150)

In `DINOLoss.forward`:

1. The **existing** `self.center` is subtracted from `teacher_output` to compute the current step's targets.
    
2. `self.update_center(teacher_output)` **(line 135)** updates the buffer **afterward**, using the **raw** (pre-centered, pre-softmax) `teacher_output`.
    
3. In multi-GPU DDP training **(line 141-143)**, `dist.all_reduce(batch_center)` is essential—without synchronizing the batch mean across GPUs, each rank would track a slightly different center. `dist` is the standard alias for `torch.distributed`. **`dist.is_available()`**: Checks whether your installed PyTorch build was compiled with the `torch.distributed` package enabled (on standard Linux/CUDA builds this is `True`; on some minimal or unsupported builds it can be `False`). **`dist.is_initialized()`**: Checks whether a distributed process group has actually been started via `dist.init_process_group(...)` (which you typically call when launching Distributed Data Parallel / DDP training across multiple GPUs with `torchrun`). **When both are `True` (multi-GPU DDP):** Each GPU only sees its own local mini-batch of `teacher_output`. `dist.all_reduce(batch_center)` sums the logit totals across **all** GPUs so every rank shares the exact same global batch mean (`batch_center / (len(teacher_output) * dist.get_world_size())`), keeping the centering buffer `self.center` synchronized across GPUs.

##### D. `DINOHead` Normalization Trick (Line 9-43)

Inside `DINOHead`, the vector is $\ell_2$-normalized onto the unit hypersphere (`F.normalize(x, dim=-1, p=2)`) **(line 41)**, and the final linear layer uses weight normalization with its magnitude scale (`original0` / $g$) frozen to `1.0` (`norm_last_layer=True`).

- This guarantees every logit $z_k$ is purely a **cosine similarity** between the normalized feature and the $k$-th prototype vector.
    
- It prevents the student/teacher from trivially scaling logit magnitudes up or down to fight the temperature parameter $\tau$.
  
Both `F.normalize(x, dim=-1, p=2)` and `weight_norm` on `last_layer` work together to turn the final linear layer into a **pure cosine similarity** operation between the image feature vector and each of the $K = 65,536$ prototype vectors.

1. How `F.normalize(x, dim=-1, p=2)` works
	After the 3-layer MLP maps the ViT's `[CLS]` token into a bottleneck vector $x \in \mathbb{R}^{d}$ (with $d = 256$), `F.normalize` divides each sample's vector by its Euclidean ($\ell_2$) norm:

$$\hat{x} = \frac{x}{\Vert{}x\Vert{}_2 + \epsilon} = \frac{x}{\sqrt{\sum_{j=1}^{d} x_j^2} + \epsilon}$$

- `dim=-1` normalizes each row (each image's 256-dim vector) independently.
    
- `p=2` specifies the $\ell_2$ norm.
    
- Geometrically, this projects every image embedding onto the **unit hypersphere** ($\Vert{}\hat{x}\Vert{}_2 = 1$), discarding the vector's magnitude and keeping only its **direction**.

2. How `last_layer` `weight_norm` works
	Normally, a linear layer `nn.Linear(256, 65536, bias=False)` has a weight matrix $W \in \mathbb{R}^{65536 \times 256}$, where each row $w_k \in \mathbb{R}^{256}$ is one prototype vector.

	Wrapping it in `weight_norm` reparameterizes each row $w_k$ into a **scalar magnitude** $g_k$ (`original0`) and a **direction vector** $v_k$ (`original1`):

$$w_k = g_k \frac{v_k}{\Vert{}v_k\Vert{}_2}$$
	By filling $g_k = 1.0$ and freezing it (`requires_grad=False`), every prototype row is forced onto the **unit hypersphere** as well:

$$\Vert{}w_k\Vert{}_2 = 1 \quad \text{for all } k \in \{1, \dots, 65536\}$$

3. How the two relate: Pure Cosine Similarity

    When you compute the $k$-th logit $z_k$ in `self.last_layer(x)`:

    $$z_k = w_k^\top \hat{x} = \underbrace{\Vert{}w_k\Vert{}_2}_{=\,1\text{ (weight\_norm)}} \cdot \underbrace{\Vert{}\hat{x}\Vert{}_2}_{=\,1\text{ (F.normalize)}} \cdot \cos(\theta_k) = \cos(\theta_k) \in [-1, 1]$$

    - `F.normalize` makes the **input feature** unit length ($\Vert{}\hat{x}\Vert{}_2 = 1$).
    - `weight_norm` (with $g=1$ frozen) makes every **prototype weight vector** unit length ($\Vert{}w_k\Vert{}_2 = 1$).
    - Together, they guarantee that the logits $z \in [-1, 1]^K$ depend **only on the angle** between the image representation and each prototype.

4. Why this matters in DINO

    - **Temperature decoupling:** Because every logit is strictly bounded in $[-1, 1]$, the softmax temperatures ($\tau_t = 0.04$, $\tau_s = 0.1$) have a consistent, predictable sharpening effect throughout training. Without normalizing both sides, the network could trivially grow $\Vert{}x\Vert{}_2$ or $\Vert{}w_k\Vert{}_2$ to make the softmax arbitrarily sharp, effectively bypassing $\tau$.
    - **Preventing shortcut collapse:** A model could otherwise inflate the norm of a few lucky prototype rows $w_k$ so they dominate the logits regardless of the input direction. Constraining both $\hat{x}$ and $w_k$ to the unit sphere forces the network to optimize **angular separation** instead of scale.

##### E. Schedules That Matter in Practice

While the snippet above shows fixed constants for clarity, the paper uses two important schedules over the course of training:

1. **Teacher EMA momentum (`momentum`):** Cosine-scheduled from **`0.996` $\rightarrow$ `1.0`**. Early on, the teacher updates faster to track rapid learning; late in training, it moves very slowly to stabilize fine-grained representations.
    
2. **Teacher temperature (`teacher_temp`):** Linearly warmed up from **`0.04` $\rightarrow$ `0.07`** over the first 30 epochs (or kept at `0.04` for shorter runs). Too high a temperature at initialization can encourage early collapse before meaningful clusters form.
    
3. **Skip weight decay on biases & LayerNorm:** Like most ViT training recipes, weight decay (cosine `0.04` $\rightarrow$ `0.4`) is applied only to weight matrices, not biases or norm parameters.


#### Plugging in a ResNet (`torchvision`)
```python
import torchvision.models as models
import torch.nn as nn

# 1. Load backbone without pretrained weights
backbone = models.resnet50(weights=None)
embed_dim = backbone.fc.in_features      # 2048 for ResNet-50

# 2. Remove the 1000-class linear head
backbone.fc = nn.Identity()

# 3. Wrap into MultiCropWrapper with matching in_dim
student = MultiCropWrapper(backbone, DINOHead(in_dim=embed_dim, out_dim=65536))
teacher = copy.deepcopy(student)
```
A standard `resnet50` ends with a classification layer `fc = nn.Linear(2048, 1000)` that maps the 2048-dim pooled feature vector to 1,000 ImageNet class logits.

- Setting `backbone.fc = nn.Identity()` replaces that linear layer with a no-op pass-through layer.
    
- Instead of outputting `[B, 1000]` class scores, the backbone outputs the raw **`[B, 2048]` feature vector** so it can be fed into `DINOHead(in_dim=2048, out_dim=65536)`.
##### Plugging in a Vision Transformer (`timm`)
```python
import timm

# 1. Load ViT without classification head (num_classes=0)
#    dynamic_img_size=True enables bicubic interpolation of pos_embed for 96x96 crops
backbone = timm.create_model(
    "vit_small_patch16_224",
    pretrained=False,
    num_classes=0,          # Returns the [CLS] token directly
    dynamic_img_size=True,  # Crucial for multi-crop (224x224 + 96x96)
)
embed_dim = backbone.embed_dim  # 384 for ViT-S, 768 for ViT-B

# 2. Wrap into MultiCropWrapper
student = MultiCropWrapper(backbone, DINOHead(in_dim=embed_dim, out_dim=65536))
teacher = MultiCropWrapper(
    timm.create_model(
        "vit_small_patch16_224",
        pretrained=False,
        num_classes=0,
        dynamic_img_size=True,
    ),
    DINOHead(in_dim=embed_dim, out_dim=65536),
)
teacher.load_state_dict(student.state_dict())
```

`timm.create_model(...)` is a factory function from the **PyTorch Image Models (`timm`)** library that builds a Vision Transformer backbone ready to plug into DINO's `MultiCropWrapper`.

Each argument configures a specific part of the architecture:

##### 1. `"vit_small_patch16_224"`

The model architecture identifier. Breaking down the name:

- **`vit_small`**: A small Vision Transformer with an embedding dimension (`embed_dim`) of **`384`**, **`12`** Transformer blocks, and **`6`** attention heads (~22M parameters).
    
- **`patch16`**: Splits the input image into non-overlapping **$16 \times 16$ pixel patches** via a `Conv2d(3, 384, kernel_size=16, stride=16)` layer.
    
- **`224`**: The model's default/reference input resolution ($224 \times 224$), which initializes its positional embedding table for a $14 \times 14 = 196$ patch grid (plus 1 `[CLS]` token = 197 positions).
##### 2. `pretrained=False`

Initializes all model weights **randomly** instead of downloading ImageNet-pretrained weights. In DINO, the whole goal is self-supervised pretraining from scratch without human labels, so starting from supervised pretrained weights would defeat the experiment.

##### 3. `num_classes=0`

Removes the final linear classification head (`self.head = nn.Identity()`) so the model outputs the raw **`[N, 384]` feature vector** (the `[CLS]` token after the final LayerNorm) instead of 1,000 ImageNet class logits.

- With `num_classes=1000` (default), `backbone(x)` returns `[N, 1000]`.
    
- With `num_classes=0`, `backbone(x)` returns **`[N, 384]`**, which matches `DINOHead(in_dim=384, out_dim=65536)`.
    

##### 4. `dynamic_img_size=True`

Allows the ViT to accept **multiple input resolutions** (e.g., both $224 \times 224$ global crops and $96 \times 96$ local crops) without throwing a shape mismatch error. Internally, it enables two behaviors:

- Turns off the strict size check inside `PatchEmbed` so any input divisible by 16 is accepted ($224 \times 224 \rightarrow 14 \times 14$ patches; $96 \times 96 \rightarrow 6 \times 6$ patches).
    
- Dynamically **interpolates `pos_embed`** using bicubic resizing whenever the patch grid size differs from $14 \times 14$, keeping the `[CLS]` position embedding untouched and resizing only the spatial patch grid to match the current crop.
    

### What It Returns

Calling `timm.create_model(...)` with these exact arguments gives you a `VisionTransformer` object whose forward pass transforms:

- Global batch `[2 * B, 3, 224, 224]` $\rightarrow$ **`[2 * B, 384]`**
    
- Local batch `[8 * B, 3, 96, 96]` $\rightarrow$ **`[8 * B, 384]`**
    

Both match `DINOHead(in_dim=384, out_dim=65536)` cleanly inside `MultiCropWrapper`.
## 4. Primer: ConvNets

##### 4.1 What is convnet?

A **ConvNet**—short for **Convolutional Neural Network (CNN)**—is the classic deep learning architecture designed specifically to process grid-like data such as images. **ResNet** and **ConvNeXt** (both mentioned earlier in the context of DINO) are examples of ConvNets.

While a **Vision Transformer (ViT)** chops an image into patches and processes them as a sequence with self-attention, a **ConvNet** scans the image using small, sliding **convolutional filters (kernels)**.

##### 4.2 How a convnet works?

A typical ConvNet builds understanding hierarchically through stacked layers:

1. **Convolutional Layers (`Conv2d`):** Small learnable filters (commonly $3 \times 3$) slide across the image computing dot products at each position. Each filter acts as a pattern detector—the exact same filter weights are shared across the entire image (translation equivariance).
    
2. **Nonlinearities & Normalization:** Activations like ReLU or GELU plus normalization (e.g., BatchNorm or LayerNorm) follow each convolution.
    
3. **Downsampling (Strided Convolutions / Pooling):** As the network gets deeper, spatial resolution ($H \times W$) shrinks while the number of channels grows. This forces the network to build a hierarchy of features:
    
    - **Early layers** detect simple local patterns (edges, colors, gradients).
        
    - **Middle layers** combine those into textures, corners, and object parts (eyes, wheels).
        
    - **Deep layers** combine parts into high-level semantic concepts (faces, cars, scenes).
        
4. **Global Pooling:** At the end, an `AdaptiveAvgPool2d((1, 1))` collapses the final spatial grid into a single feature vector (e.g., `2048`-dim for ResNet-50), which feeds into a classifier or—in DINO's case—the `DINOHead`.