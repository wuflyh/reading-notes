---
title: |-
  OneRec: Unifying Retrieve and Rank with Generative
  Recommender and Preference Alignment
date: 2026-12-09T15:58:24-08:00
tags:
  - GR
  - Search
  - Recommendation
  - Ranking
categories:
  - Retrieval & Ranking
math: true
draft: false
meta:
  authors: [Jiaxin Deng et al.]
  venue: ""
  url: "https://arxiv.org/abs/2502.18965"
  year: 2025
  month: 2
  rating: 3
---
{{< paper >}}

## 1. Summary

OneRec replaces the traditional multi-stage cascaded recommendation pipeline (retrieve → pre-rank → rank) with a single end-to-end generative model. It trains an encoder-decoder transformer model that consumes a structured sequence representing the user's current state and interaction history and autoregressively generates an entire coherent session of semantic item IDs. In addition, OneRec adapts Direct Preference Optimization (DPO) and Iterative Preference Alignment (IPA) strategy using a personalized reward model to sample self-hard negatives from the beam search results and iteratively align generated sessions with user engagement goals. Deployed in **Kuaishou**'s main short-video scene, OneRec achieved a **~1.6%–1.68%** increase in total watch time and a **~6.56%** increase in average view duration over the existing cascaded system.
## 2. Input and Output
#### Multi-modal video Embeddings $\mathbf{e}_i$

OneRec trains its multimodal encoder with **dual objectives**: (1) an **Item-to-Item (I2I) contrastive loss** ($\mathcal{L}_{\text{I2I}}$) to align collaboratively similar videos, paired with (2) a **generative caption loss** ($\mathcal{L}_{\text{caption\_gen}}$) to preserve semantic grounding and prevent representation collapse/hallucination.

First, feed multiple video keyframes, cover images, ASR/OCR transcripts, and captions into a Vision-Language Model (like MiniCPM-V-8B) produces a long variable-length sequence of hundreds of token embeddings:

$$\mathbf{M}_i \in \mathbb{R}^{L_{\text{raw}} \times d_{\text{vlm}}} \quad (\text{where } L_{\text{raw}} \text{ can be } 500\text{–}2,000+ \text{ tokens})$$
Next, pass $\mathbf{M}_i$ into a **QFormer** initialized with a small, fixed number of learnable query vectors $N_q$ (for example, $N_q = 4$ or $8$ query tokens) and output a fixed-size matrix of **$N_q$ compressed multimodal token vectors**: $$\tilde{\mathbf{M}}_i = [\tilde{\mathbf{m}}_{i,1},\; \tilde{\mathbf{m}}_{i,2},\; \dots,\; \tilde{\mathbf{m}}_{i,N_q}] \in \mathbb{R}^{N_q \times d_{\text{vlm}}}$$
On the one hand, pull the compressed multimodal representations $(\tilde{\mathbf{M}}_i, \tilde{\mathbf{M}}_j)$ of collaboratively related video pairs $(i, j) \in \mathcal{D}_{\text{pair}}$ closer together while pushing apart in-batch negatives via InfoNCE loss:

$$\mathcal{L}_{\text{I2I}} = -\frac{1}{\vert{}\mathcal{B}\vert{}} \sum_{(i, j) \in \mathcal{B}} \log \frac{\exp\big(\text{sim}(\tilde{\mathbf{M}}_i, \tilde{\mathbf{M}}_j) / \tau\big)}{\sum_{(i', j') \in \mathcal{B}} \exp\big(\text{sim}(\tilde{\mathbf{M}}_i, \tilde{\mathbf{M}}_{j'}) / \tau\big)}$$
On the other hand, all $N_q$ vectors $[\tilde{\mathbf{m}}_{i,1}, \dots, \tilde{\mathbf{m}}_{i,N_q}]$ are fed as a short soft-prompt sequence into LLaMA3 so the LLM can reconstruct the video's full text description to minimize the Caption Generation Loss ($\mathcal{L}_{\text{caption\_gen}}$): $$\mathcal{L}_{\text{caption\_gen}} = -\sum_k \log P\big(t_{k+1} \mid [t_1, t_2, \dots, t_k]\big)$$
Lastly, the $N_q$ vectors are aggregated (via mean pooling / concatenation + linear projection) and L2-normalized into **one single dense float vector**: $$\mathbf{e}_i = \text{L2\_norm}\!\left(\text{Proj}\big(\text{Pool}(\tilde{\mathbf{M}}_i)\big)\right) \in \mathbb{R}^d$$
Furthermore, $\mathbf{e}_i$ is quantized via K-Means into 3 discrete Semantic IDs $(s_i^1, s_i^2, s_i^3)$.
and, A **fused dense vector** $v_i^h$ built from `Embed(s¹, s², s³)` + `video_id` + `author_id` + watch duration & interaction signals, acting as the building block to the input to the encoder $\mathbf{h}_s, \mathbf{h}_p, \mathbf{h}_l$.
#### The Input to the encoder

The encoder input is packed into a **fixed sequence length** of **$405$ tokens** (per the OneRec Technical Report, arXiv:2506.13695), with each position represented as a dense vector of dimension $d_{\text{model}} = 1024$ (for the production 0.935B MoE model).

The encoder input $\mathbf{z} = [\mathbf{h}_u;\; \mathbf{h}_s;\; \mathbf{h}_p;\; \mathbf{h}_l] + \mathbf{e}_{\text{pos}}$ concatenates four fixed-length pathways:

##### Static User Pathway ($\mathbf{h}_u$): 1 token
User ID, age, gender, and static profile attributes projected into a single $d_{\text{model}}$ token.

##### Short-Term Behavior Pathway ($\mathbf{h}_s$): 20 tokens
The user's most recent $20$ interactions (including `video_id`, `author_id`, tags, timestamp, playback duration, video duration, and interaction labels). Shorter histories are padded.

##### Positive-Feedback Pathway ($\mathbf{h}_p$) : 256 tokens
Up to $256$ recent high-engagement interactions (likes, follows, long watches). Shorter histories are padded.

##### Lifelong / Lifecycle Pathway ($\mathbf{h}_l$): 128 tokens
Compresses up to **100,000** historical interactions via a 2-layer QFormer using $N_q = 128$ learnable query vectors.

#### The input to the decoder

The decoder receives `[BOS]` followed by the ground-truth target session's **discrete Semantic IDs** $[s_1^1, s_1^2, s_1^3, \dots, s_m^1, s_m^2, s_m^3]$, which are mapped to vectors via the decoder's trainable Semantic ID embedding table.

## 3. Method
#### Stage 1: SFT
##### A. Encoder Input Sequence ($\mathbf{X}_{\text{enc}}$)
Given user profile features $\mathbf{u}$ and historical interaction logs $\mathcal{H}_u$ prior to request timestamp $t$, OneRec constructs four fixed-length pathways:
1. Static User Pathway ($\mathbf{h}_u \in \mathbb{R}^{1 \times d_{\text{model}}}$):$$\mathbf{h}_u = \text{MLP}_u\big(\mathbf{E}_{\text{uid}}(u) \oplus \mathbf{E}_{\text{age}}(u) \oplus \mathbf{E}_{\text{gender}}(u) \oplus \mathbf{e}_{\text{stats}}(u)\big)$$
2. **Item-Level Feature Fusion (for each interaction $v_i^h$ in Short-Term and Positive-Feedback pathways):** Each historical video $v_i^h$ has precomputed discrete Semantic IDs $(s_i^1, s_i^2, s_i^3) \in \{1, \dots, K\}^3$, item/creator IDs, and continuous/categorical feedback:$$\mathbf{h}_i = \text{MLP}_{\text{item}}\Big( \bigoplus_{l=1}^{3} \mathbf{E}_{\text{sem}}^{(l)}(s_i^l) \;\oplus\; \mathbf{E}_{\text{vid}}(v_i^h) \;\oplus\; \mathbf{E}_{\text{auth}}(a_i) \;\oplus\; \mathbf{E}_{\text{tag}}(c_i) \;\oplus\; \phi_{\text{time}}(\Delta t_i, d_{\text{play},i}, d_{\text{vid},i}) \;\oplus\; \mathbf{E}_{\text{act}}(y_i) \Big) \in \mathbb{R}^{d_{\text{model}}}$$ **Short-Term Pathway ($\mathbf{H}_s \in \mathbb{R}^{L_s \times d_{\text{model}}}$):** Most recent $L_s = 20$ interactions (padded if fewer). 
   **Positive-Feedback Pathway ($\mathbf{H}_p \in \mathbb{R}^{L_p \times d_{\text{model}}}$):** Most recent $L_p = 256$ high-engagement interactions (padded if fewer).
3. **Lifelong Behavior Pathway ($\mathbf{H}_l \in \mathbb{R}^{N_q \times d_{\text{model}}}$):** Up to $10^5$ historical interaction embeddings $\mathbf{H}_{\text{raw}} \in \mathbb{R}^{L_{\text{raw}} \times d_{\text{model}}}$ are compressed via a 2-layer QFormer with $N_q = 128$ learnable query tokens $\mathbf{Q}_l \in \mathbb{R}^{128 \times d_{\text{model}}}$: $$\mathbf{H}_l = \text{QFormer}\big(\mathbf{Q}_l, \mathbf{H}_{\text{raw}}\big) \in \mathbb{R}^{128 \times d_{\text{model}}}$$
4. Concatenated Encoder Input ($\mathbf{Z}_{\text{enc}}^{(0)} \in \mathbb{R}^{N_{\text{total}} \times d_{\text{model}}}$, where $N_{\text{total}} = 405$): $$\mathbf{Z}_{\text{enc}}^{(0)} = \big[\mathbf{h}_u \;;\; \mathbf{H}_s \;;\; \mathbf{H}_p \;;\; \mathbf{H}_l\big] + \mathbf{E}_{\text{pos}}^{\text{enc}}$$ with binary padding mask $\mathbf{M}_{\text{pad}} \in \{0, 1\}^{N_{\text{total}}}$ ($0$ on padded positions).  
##### B. Bidirectional Transformer Encoder
The encoder applies $N_{\text{enc}}$ pre-norm Transformer layers with bidirectional Multi-Head Self-Attention (MHSA) and Feed-Forward Networks (FFN) to produce contextualized user representations:

For layer $\ell = 1, \dots, N_{\text{enc}}$:

$$\tilde{\mathbf{Z}}_{\text{enc}}^{(\ell)} = \mathbf{Z}_{\text{enc}}^{(\ell-1)} + \text{MHSA}\Big(\text{RMSNorm}\big(\mathbf{Z}_{\text{enc}}^{(\ell-1)}\big),\; \mathbf{M}_{\text{pad}}\Big)$$

$$\mathbf{Z}_{\text{enc}}^{(\ell)} = \tilde{\mathbf{Z}}_{\text{enc}}^{(\ell)} + \text{FFN}\Big(\text{RMSNorm}\big(\tilde{\mathbf{Z}}_{\text{enc}}^{(\ell)}\big)\Big)$$

where for head $j \in \{1, \dots, H\}$ with head dimension $d_k = d_{\text{model}} / H$:

$$\text{Attn}_j(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}_j \mathbf{K}_j^\top}{\sqrt{d_k}} + \log \mathbf{M}_{\text{pad}}\right)\mathbf{V}_j$$

The final encoder memory passed to the decoder is:

$$\mathbf{H}_{\text{enc}} = \text{RMSNorm}\big(\mathbf{Z}_{\text{enc}}^{(N_{\text{enc}})}\big) \in \mathbb{R}^{N_{\text{total}} \times d_{\text{model}}}$$
##### C. Autoregressive MoE Transformer Decoder
###### C(1). Target Session Tokenization & Teacher-Forcing Input
A ground-truth target session $\mathcal{S} = \{v_1, v_2, \dots, v_m\}$ of $m$ videos is flattened into $T = 3m$ discrete Semantic ID tokens:

$$\mathbf{y} = \big(y_1, y_2, \dots, y_{3m}\big) = \big(s_1^1, s_1^2, s_1^3,\; s_2^1, s_2^2, s_2^3,\; \dots,\; s_m^1, s_m^2, s_m^3\big)$$

Prepending `[BOS]` ($y_0 = \text{BOS}$) gives the shifted decoder input sequence of length $T = 3m$:

$$\mathbf{Z}_{\text{dec}}^{(0)} = \big[\mathbf{e}_{\text{BOS}},\; \mathbf{E}_{\text{dec}}^{(1)}(s_1^1),\; \mathbf{E}_{\text{dec}}^{(2)}(s_1^2),\; \dots,\; \mathbf{E}_{\text{dec}}^{(2)}(s_m^2)\big] + \mathbf{E}_{\text{pos}}^{\text{dec}} \in \mathbb{R}^{3m \times d_{\text{model}}}$$

_(Note: Each codebook level $l \in \{1, 2, 3\}$ uses an offset vocabulary range $[(l-1)K, lK - 1]$ so level-1, level-2, and level-3 tokens have distinct embeddings and output logits.)_

###### C(2). Decoder Layer Operations (Causal Self-Attention + Cross-Attention + Sparse MoE)
For decoder layer $\ell = 1, \dots, N_{\text{dec}}$:

1. **Causal Masked Self-Attention** (with lower-triangular causal mask $\mathbf{M}_{\text{causal}}$):
    
    $$\mathbf{U}^{(\ell)} = \mathbf{Z}_{\text{dec}}^{(\ell-1)} + \text{CausalMHSA}\Big(\text{RMSNorm}\big(\mathbf{Z}_{\text{dec}}^{(\ell-1)}\big),\; \mathbf{M}_{\text{causal}}\Big)$$
    
2. **Encoder-Decoder Cross-Attention** (attending over $\mathbf{H}_{\text{enc}}$):
    
    $$\mathbf{V}^{(\ell)} = \mathbf{U}^{(\ell)} + \text{CrossMHSA}\Big(\text{RMSNorm}\big(\mathbf{U}^{(\ell)}\big),\; \mathbf{H}_{\text{enc}},\; \mathbf{H}_{\text{enc}},\; \mathbf{M}_{\text{pad}}\Big)$$
    
3. **Sparse Mixture-of-Experts (MoE) FFN:**
    
    Each token representation $\mathbf{x}_t = \text{RMSNorm}(\mathbf{v}_t^{(\ell)}) \in \mathbb{R}^{d_{\text{model}}}$ is routed to the top-$k$ experts among $E$ SwiGLU experts $\{\text{FFN}_1, \dots, \text{FFN}_E\}$:
    
    $$\mathbf{g}_t = \text{softmax}\big(\mathbf{W}_g^{(\ell)} \mathbf{x}_t\big) \in \mathbb{R}^E, \qquad \mathcal{T}_t = \text{TopK}(\mathbf{g}_t, k)$$
    
    $$\text{MoE}(\mathbf{x}_t) = \sum_{e \in \mathcal{T}_t} \tilde{g}_{t,e}\, \text{FFN}_e(\mathbf{x}_t), \qquad \tilde{g}_{t,e} = \frac{g_{t,e}}{\sum_{e' \in \mathcal{T}_t} g_{t,e'}}$$
    
    $$\mathbf{z}_{\text{dec}, t}^{(\ell)} = \mathbf{v}_t^{(\ell)} + \text{MoE}(\mathbf{x}_t)$$
    $\mathbf{v}_t^{(\ell)}$: **Post-cross-attention hidden state (residual stream input).** Represents token $t$'s representation after both causal self-attention (attending to preceding target tokens $y_{<t}$) and encoder-decoder cross-attention (attending to the user's 405-token history $\mathbf{H}_{\text{enc}}$) in layer $\ell$, _before_ entering the FFN/MoE block. 
    
    $\mathbf{x}_t$: **Pre-norm input to the MoE block.** Defined as $\mathbf{x}_t = \text{RMSNorm}(\mathbf{v}_t^{(\ell)})$, applying Root Mean Square Layer Normalization to stabilize router logits and expert activations.
    
    $\text{MoE}(\mathbf{x}_t)$:**Sparse Mixture-of-Experts transformation.** Routes $\mathbf{x}_t$ via a gating network $\mathbf{W}_g^{(\ell)}$ to the top-$k$ selected SwiGLU experts out of $E$ total experts, returning their gate-weighted sum $\sum_{e \in \mathcal{T}_t} \tilde{g}_{t,e}\,\text{FFN}_e(\mathbf{x}_t)$.
    
    $\mathbf{z}_{\text{dec}, t}^{(\ell)}$:**Output hidden state of decoder layer $\ell$ at position $t$.** Combines the unnormalized residual path $\mathbf{v}_t^{(\ell)}$ with the expert-transformed update $\text{MoE}(\mathbf{x}_t)$, and serves directly as the input token representation $\mathbf{z}_{\text{dec}, t}^{(\ell+1-1)}$ into the next decoder layer $\ell + 1$ (or into the final RMSNorm + vocabulary projection head when $\ell = N_{\text{dec}}$).
###### C(3). Next-Token Probability Distribution
At step $t \in \{1, \dots, 3m\}$ (corresponding to codebook level $l = ((t - 1) \bmod 3) + 1$), the hidden state $\mathbf{h}_{\text{dec}, t} = \text{RMSNorm}(\mathbf{z}_{\text{dec}, t}^{(N_{\text{dec}})})$ is projected onto the level-$l$ codebook vocabulary $\mathbf{W}_{\text{out}}^{(l)} \in \mathbb{R}^{K \times d_{\text{model}}}$:

$$P_\theta\big(y_t \mid y_{<t}, \mathcal{H}_u\big) = \text{softmax}\!\left(\mathbf{W}_{\text{out}}^{(l)} \mathbf{h}_{\text{dec}, t}\right)_{y_t}$$

##### D. Stage-1 SFT Training Objective

The entire encoder-decoder model is trained end-to-end by minimizing the autoregressive Next-Token Prediction (NTP) cross-entropy loss over the target session's $3m$ Semantic IDs, combined with an auxiliary MoE load-balancing loss $\mathcal{L}_{\text{aux}}$:

$$\mathcal{L}_{\text{SFT}}(\theta) = -\mathbb{E}_{(\mathcal{H}_u, \mathcal{S}) \sim \mathcal{D}_{\text{SFT}}} \left[ \sum_{j=1}^{m} \sum_{l=1}^{3} \log P_\theta\!\left(s_j^l \;\middle\vert{}\; s_{<j}^{1:3},\, s_j^{<l},\, \mathcal{H}_u\right) \right] + \alpha_{\text{bal}} \mathcal{L}_{\text{aux}}$$

where the standard MoE load-balancing term across $E$ experts for a batch of $B_{\text{tok}}$ tokens is:

$$\mathcal{L}_{\text{aux}} = E \sum_{e=1}^{E} f_e \, P_e, \qquad f_e = \frac{1}{B_{\text{tok}}} \sum_{t=1}^{B_{\text{tok}}} \mathbb{I}(e \in \mathcal{T}_t), \qquad P_e = \frac{1}{B_{\text{tok}}} \sum_{t=1}^{B_{\text{tok}}} g_{t,e}$$
![](OneRec-Architecture.png)
#### Stage 2: IPA
Starting from the Stage-1 SFT checkpoint ($\pi_{\theta_0}$), IPA repeats three steps across multiple rounds:
- **On-Policy Rollout:** On a small subset of user requests (~1% of training data), the current policy $\pi_{\theta_t}$ runs beam search ($N = 128$) to generate 128 candidate sessions $\{\mathcal{S}_1, \dots, \mathcal{S}_{128}\}$.
    
- **Reward Scoring & Pair Selection:** A frozen, multi-task **Personalized Reward Model (RM)** scores every candidate session on predicted watch time and interaction rates (likes, follows, comments).
    
    - **Chosen ($y_w$):** The highest-reward rollout from the beam pool.
        
    - **Rejected ($y_l$):** A low-reward rollout from the _same_ beam pool—acting as a **self-hard negative** (a session $\pi_{\theta_t}$ already considers likely, yet the RM predicts will perform poorly).
        
- **DPO Policy Update:** OneRec optimizes the standard DPO objective on these freshly mined $(\mathcal{H}_u, y_w, y_l)$ pairs to obtain $\pi_{\theta_{t+1}}$, then updates the reference policy ($\pi_{\text{ref}} \leftarrow \pi_{\theta_{t+1}}$) for the next round.
- The **Direct Preference Optimization (DPO)** loss function is:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

**$\pi_\theta(y \mid x)$**: Sequence probability assigned to output $y$ given input $x$ by the trainable policy model (computed as the product of autoregressive next-token probabilities $\prod_{t=1}^{T} P_\theta(y_t \mid y_{\lt t}, x)$).

**$\pi_{\text{ref}}(y \mid x)$**: Sequence probability assigned by the frozen reference policy (initialized from the Stage-1 SFT checkpoint, or updated at the end of each IPA round).

**$y_w, y_l$**: Preferred (**chosen**) output sequence $y_w$ and dispreferred (**rejected**) output sequence $y_l$ for the same input $x$.

**$\sigma(\cdot)$**: Logistic sigmoid function, $\sigma(z) = \frac{1}{1 + e^{-z}}$.

**$\beta$**: Inverse-temperature hyperparameter ($\beta > 0$) controlling the strength of the KL-divergence penalty keeping $\pi_\theta$ close to $\pi_{\text{ref}}$.

- **DPO parameterizes the implicit reward** of a sequence $y$ as: $$\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$

Taking the gradient with respect to $\theta$ yields: $$\nabla_\theta \mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\beta \, \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \Big[ \underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{Higher weight when } \pi_\theta \text{ ranks } y_l \text{ above } y_w} \Big( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \Big) \Big]$$ This increases the log-likelihood of $y_w$, decreases the log-likelihood of $y_l$, and dynamically scales the update magnitude by how badly the current policy misranks the pair.
![](OneRec-IPA.png)
#### Personalized Reward Model
Each training or inference instance takes a user's historical context $\mathcal{H}_u$ paired with a **complete candidate session** $\mathcal{S} = \{v_1, v_2, \dots, v_m\}$ (typically $m = 5\text{–}10$ videos). The $m$ target video representations undergo **bidirectional self-attention across the session** and **cross-attention with the user history $\mathcal{H}_u$**, producing a pooled session representation $\mathbf{z}_{\text{sess}} \in \mathbb{R}^d$.

Next, Multi-Task Head prediction is performed. Separate MLP towers map $\mathbf{z}_{\text{sess}}$ to predicted **session-level engagement metrics**:

- $\hat{y}^{\text{swt}} \in \mathbb{R}$: Predicted total/average session watch time
    
- $\hat{y}^{\text{ltr}} \in (0, 1)$: Predicted session like rate
    
- $\hat{y}^{\text{ftr}} \in (0, 1)$: Predicted session follow rate
    
- $\hat{y}^{\text{ctr}} \in (0, 1)$: Predicted session comment rate
Scalar Reward Score (During IPA / Reranking) is a combination of predicted task heads for scoring beam-search rollouts $\mathcal{S}_i$: $$r(u, \mathcal{S}_i) = \sum_{k \in \{\text{swt}, \text{ltr}, \text{ftr}, \text{ctr}, \dots\}} w_k \, \hat{y}_i^k \in \mathbb{R}$$
The supervised multi-task loss combines regression loss (MSE / Huber) for continuous watch time and Binary Cross-Entropy (BCE) for each interaction head:

$$\mathcal{L}_{\text{RM}} = \lambda_{\text{swt}} \, \ell_{\text{reg}}\!\left(\hat{y}^{\text{swt}}, y^{\text{swt}}\right) + \sum_{k \in \{\text{ltr}, \text{ftr}, \text{ctr}, \dots\}} \lambda_k \, \text{BCE}\!\left(\hat{y}^k, y^k\right)$$
## 4. Personal Insights

- OneRec decouples representation learning from sequence generation, the entire downstream transformer is bounded by how well $\mathbf{e}_i \in \mathbb{R}^d$ encodes collaborative co-occurrence signals _before_ quantization.

- Turning continuous vectors into discrete 3-token tuples $(s^1, s^2, s^3)$ via Residual Balanced K-Means introduces brittleness.

-  Replacing real user counterfactuals with an on-policy loop driven by a frozen Reward Model introduces multiple compounding biases, RL with online user feedback might be better.
