---
title: "OneSearch: A Preliminary Exploration of the Unified End-to-End Generative Framework for E-commerce Search"
date: 2026-12-12T14:22:18-08:00
tags:
  - GR
  - Search
  - Transformer
categories:
  - Retrieval & Ranking
math: true
draft: false
meta:
  authors:
    - Ben Chen et al.
  venue: ""
  url: https://arxiv.org/abs/2509.03236
  year: 2025
  month: 9
  rating: 3
---
{{< paper >}}

## 1. Summary

OneSearch replaces the traditional multi-stage cascading architecture (MCA: recall $\rightarrow$ pre-ranking $\rightarrow$ ranking) with a single generative Transformer built around three core modules:

A. **Keyword-Enhanced Hierarchical Quantization Encoding (KHQE)** that constructs item SIDs from collaborative-semantic alignment, NER core keyword enhancement and hybrid RQ-OPQ Tokenization 

B. **Multi-View User Behavior Sequence Injection** that infers search intent given that queries are short or ambiguous via injecting user history at three granularities -  representing user from a time-decayed weighted sum of clicked item SIDs, feeding recent search queries ($\text{Seq}_q$) and  clicked item SIDs ($\text{Seq}_{\text{short}}$) directly as tokens in the prompt and injecting compressed long-term click, order, and Search Relevant Unit (RSU) histories into the encoder

C. **Preference-Aware Reward System (PARS)** that trains in two phases: Three-Stage SFT and adaptive reward modeling with hybrid ranking

The results: 
1. Offline Retrieval: HitRate@350 rose from **51.74%** (online MCA) to **66.46%**
2. Online A/B Test Gains (Full OneSearch with RM selection vs. Multi-Stage Cascading Architecture):
		i. **+1.67%** item CTR and **+3.14%** page-view CTR
		ii. **+1.78%** page-view conversion rate (CVR)
		iii. **+2.40%** buyer volume and **+3.22%** order volume

3. **System Efficiency:** Reduced operational expenditure (OpEx) by **75.40%** and boosted Model FLOPs Utilization (MFU) from **3.26%** (fragmented MCA pipeline) to **27.32%**.
## 2. Method
![](OneSearch-Architecture.png)
#### 2.1 KHQE
##### i. Shared Vector Space via Contrastive Learning & Relevance Alignment

OneSearch trains a **single shared distilled BGE encoder** that encodes both queries ($\mathbf{e}_q \in \mathbb{R}^d$) and items ($\mathbf{e}_i \in \mathbb{R}^d$) into the same embedding space. For a **query**, BGE encodes the raw query text. For an **item**, BGE encodes concatenated content and business signals: item title, price, keywords, OCR text, and statistical engagement metrics (clicks, add-to-carts, purchases). Using high-quality pairs mined from search logs (via ItemCF and Swing, filtered to cosine similarity $> 0.6$), the shared BGE encoder is fine-tuned with a composite loss:

$$\mathcal{L}_{\text{align}} = \lambda_1 \mathcal{L}_{q2q} + \lambda_2 \mathcal{L}_{i2i} + \lambda_3 \mathcal{L}_{q2i} + \lambda_4 \mathcal{L}_{\text{rank}} + \lambda_5 \mathcal{L}_{\text{rel}}$$
##### ii. NER Core Keyword Enhancement (Symmetric Across Queries and Items)

OneSearch applies the **exact same keyword enhancement formula** to both query embeddings and item embeddings. An NER model identifies structured attributes across **18 e-commerce entity types** (_Brand, Material, Style, Function, Color, Model, Specifications, Price, Season, Audience_, etc.) from the query text or item title, filtering out non-semantic marketing noise. 

Each extracted NER keyword is encoded by the same BGE encoder, averaged, and blended back into the raw embedding with equal $50/50$ weight before L2 normalization:

$$\tilde{\mathbf{e}} = \text{L2\_norm}\!\left(0.5 \cdot \mathbf{e}_{\text{raw}} + 0.5 \cdot \text{mean}\!\big(\{\mathbf{e}_{w_1}, \dots, \mathbf{e}_{w_k}\}\big)\right)$$
Instead of letting 20 words in a title share $1/20$th of the attention budget each, the 3–5 core NER entities now command **at least 50% of the vector's directional variance**.
##### iii. Joint RQ-OPQ Quantization into a Shared SID Vocabulary

**All enhanced query embeddings and item embeddings are pooled together** and quantized by a single shared **RQ-OPQ** tokenizer into a 5-token Semantic ID. First is **3-Layer Residual K-Means (`RQ`)** that are trained jointly on the combined query + item embeddings (e.g., cluster sizes `4096-1024-512` or `1024-1024-1024`). Each layer assigns the residual vector to the nearest centroid and subtracts it. Hence each query/item receives 3 RQ prefixes **(rq1, rq2, rq3)**. Next is **2-Subspace Optimized Product Quantization (`OPQ`)** that is applied to the remaining RQ residual vector (again trained jointly on query + item residuals) to append 2 fine-grained sub-codes **(opq1, opq2)**.

#### 2.2 The BGE encoder's multi-task alignment objective

$$\mathcal{L}_{\text{align}} = \lambda_1 \mathcal{L}_{q2q} + \lambda_2 \mathcal{L}_{i2i} + \lambda_3 \mathcal{L}_{q2i} + \lambda_4 \mathcal{L}_{\text{rank}} + \lambda_5 \mathcal{L}_{\text{rel}}$$
##### i. $\mathcal{L}_{q2q}$ — Query-to-Query Contrastive Loss

**Pair Construction:** Co-occurring or behaviorally equivalent query pairs $(q, q^+)$ mined from user search sessions (e.g., sequential query reformulations within the same session or queries leading to clicks/orders on the same products).

**Mathematical Form (InfoNCE):**

$$\mathcal{L}_{q2q} = -\log \frac{\exp\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_{q^+}) / \tau\big)}{\exp\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_{q^+}) / \tau\big) + \sum_{q^-} \exp\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_{q^-}) / \tau\big)}$$
**Role:** Aligns lexical variants, synonyms, and colloquial reformulations (e.g., _"earbuds for running"_ vs. _"sport wireless bluetooth earphones"_) into the same query neighborhood even when surface words differ.

##### ii. $\mathcal{L}_{i2i}$ — Item-to-Item Contrastive Loss

**Pair Construction:** High-confidence item pairs $(i, i^+)$ mined from historical user co-engagement graphs using collaborative filtering algorithms such as **ItemCF** and **Swing** (filtering out accidental co-clicks).

**Mathematical Form (InfoNCE):**

$$\mathcal{L}_{i2i} = -\log \frac{\exp\big(\text{sim}(\mathbf{e}_i, \mathbf{e}_{i^+}) / \tau\big)}{\exp\big(\text{sim}(\mathbf{e}_i, \mathbf{e}_{i^+}) / \tau\big) + \sum_{i^-} \exp\big(\text{sim}(\mathbf{e}_i, \mathbf{e}_{i^-}) / \tau\big)}$$
**Role:** Injects **collaborative filtering (co-purchase / co-click) structure** into the item space so complementary or substitutable products cluster together during subsequent RQ-OPQ tokenization.

##### iii. $\mathcal{L}_{q2i}$ — Query-to-Item Contrastive Loss

**Pair Construction:** Positive query-item pairs $(q, i^+)$ extracted from historical search logs where users clicked or purchased item $i^+$ after issuing query $q$.

**Mathematical Form (InfoNCE):**

$$\mathcal{L}_{q2i} = -\log \frac{\exp\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_{i^+}) / \tau\big)}{\exp\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_{i^+}) / \tau\big) + \sum_{i^-} \exp\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_{i^-}) / \tau\big)}$$
**Role:** Bridges the **query-item modality gap**—pulling short search queries and longer product titles/attributes into a single unified metric space so matching queries and items land in the same RQ prefix buckets

##### iv. $\mathcal{L}_{\text{rank}}$ — Hierarchical Interaction Ranking Loss

**Why $\mathcal{L}_{q2i}$ alone isn't enough:** Standard InfoNCE treats all positive interactions equally, ignoring the e-commerce conversion funnel ($\text{order} \succ \text{add-to-cart} \succ \text{click} \succ \text{impression/skip}$).

**Pair Construction:** Graded interaction pairs $(q, i_1, i_2)$ under the same query $q$ where item $i_1$ achieved a strictly higher conversion tier than item $i_2$ (e.g., purchased $i_1$ vs. clicked-only $i_2$, or clicked $i_1$ vs. unclicked impression $i_2$).

**Mathematical Form (Pairwise Margin / RankNet Loss):**

$$\mathcal{L}_{\text{rank}} = \sum_{(q,\, i_1 \succ i_2)} \log\!\Big(1 + \exp\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_{i_2}) - \text{sim}(\mathbf{e}_q, \mathbf{e}_{i_1})\big)\Big)$$

_(or margin hinge $\max(0, m - \text{sim}(\mathbf{e}_q, \mathbf{e}_{i_1}) + \text{sim}(\mathbf{e}_q, \mathbf{e}_{i_2}))$)_

**Role:** Enforces **fine-grained conversion ordering** inside the embedding geometry so high-converting products sit closer to the query center than clickbait or impression-only items.

##### v. $\mathcal{L}_{\text{rel}}$ — LLM-Distilled Relevance Calibration Loss

**Why behavior losses alone fail:** Pure user-behavior losses ($\mathcal{L}_{q2i}, \mathcal{L}_{\text{rank}}$) suffer from popularity bias and false positives (e.g., a user clicks a phone case when searching for a phone, or clicks a popular mismatched item).

**Teacher Supervision:** OneSearch uses a large **LLM** with full query and product context to score true semantic relevance $s_{\text{LLM}}(q, i) \in [0, 1]$ on high-similarity or borderline pairs.

**Mathematical Form (MSE / Cross-Entropy Distillation Loss):**

$$\mathcal{L}_{\text{rel}} = \Big(\sigma\big(\text{sim}(\mathbf{e}_q, \mathbf{e}_i)\big) - s_{\text{LLM}}(q, i)\Big)^2$$

**Role:** Acts as a **semantic guardrail**, preventing collaborative co-click noise from pulling irrelevant accessories or popular off-topic items into the query's Semantic ID cluster.

#### 2.3 MU-Seq (Multi-View User Behavior Sequence Injection)

**Mu-Seq** is the encoder-side module responsible for feeding rich, multi-faceted user behavioral history into the generative search backbone. Because e-commerce search intent spans **both explicit search logs and implicit browsing/feed behavior** across multiple timescales, Mu-Seq organizes user history into **four complementary behavioral views**, fusing explicit Semantic IDs with implicit behavioral embeddings, and passing them into a Transformer encoder.

**Short-Term Search Behavior**$\mathcal{S}_{\text{short\_search}}$: Immediate search-session queries, clicked items, and funnel actions (cart/order) right before query $q$. Captures active comparison shopping and immediate intent shifts.

**Short-Term Recommendation (Feed) Behavior** $\mathcal{S}_{\text{short\_rec}}$: Recent item clicks/views in the platform's main recommendation feed (non-search browsing). Bridges cross-scenario discovery (e.g., seeing a jacket in the feed and then searching for it).

**Long-Term Search Behavior (SIM-Filtered)** $\mathcal{S}_{\text{long\_search}}$: Uses **General Search Unit (GSU)** / **Search-based Interest Model (SIM)** retrieval conditioned on the current query $q$ (matching category, brand, or embedding similarity) to pull relevant historical search purchases from months of logs.

**Long-Term Recommendation Behavior (SIM-Filtered)** $\mathcal{S}_{\text{long\_rec}}$: Uses query-conditioned SIM retrieval over long-horizon recommendation feed interactions to extract enduring brand, style, and price-tier preferences relevant to $q$. Query-conditioned SIM retrieval filters out irrelevant history _before_ self-attention so the encoder's context window focuses strictly on past behaviors relevant to query $q$.

Each historical item $v_i$ inside those four sequences is embedded before entering the encoder:

$$\mathbf{h}_i = \text{MLP}\Big(\underbrace{\mathbf{E}_{\text{SID}}(s_i^1, s_i^2, s_i^3, o_i^1, o_i^2)}_{\text{Explicit Hierarchical Semantic IDs}} \;\oplus\; \underbrace{\mathbf{E}_{\text{implicit}}(v_i, \text{cate}_i, \text{brand}_i, \text{shop}_i, \text{act}_i, \Delta t_i)}_{\text{Implicit Collaborative \& Action Metadata}}\Big)$$
The four views are concatenated with user profile tokens ($\mathbf{h}_u$) and the current query representation ($\mathbf{h}_q$, combining BGE query embeddings, NER keywords, and query Semantic IDs), separated by **view-type / segment embeddings** (Telling the bidirectional Transformer encoder which pathway each token originated from)$\mathbf{e}_{\text{view}}$ and positional encodings $\mathbf{e}_{\text{pos}}$:

$$\mathbf{Z}_{\text{enc}}^{(0)} = \Big[\mathbf{h}_u \;;\; \mathbf{h}_q \;;\; \mathbf{H}_{\text{short\_search}} \;;\; \mathbf{H}_{\text{short\_rec}} \;;\; \mathbf{H}_{\text{long\_search}} \;;\; \mathbf{H}_{\text{long\_rec}}\Big] + \mathbf{e}_{\text{view}} + \mathbf{e}_{\text{pos}}$$

#### 2.4  3-stage SFTs
All three stages of OneSearch’s 3-stage SFT use the **exact same underlying encoder-decoder model architecture** but vary in input/output tasks.

##### Stage 1: Semantic Content Alignment (3 Sub-Tasks)
Stage 1 teaches the model to translate between natural language and the new RQ-OPQ Semantic IDs. 

**Sub-task (a) Text $\rightarrow$ SID:**

- _Encoder Input:_ Query text or product item title/attributes.
    
- _Decoder Output:_ The corresponding **single Query SID or Item SID** (a 3-token tuple from RQ-Kmeans + OPQ).

- **Sub-task (b) SID $\rightarrow$ Text:**
    
    - _Encoder Input:_ A Query SID or Item SID.
        
    - _Decoder Output:_ **Raw natural language text** (reconstructing the original query or item title).
        
- **Sub-task (c) Text $\rightarrow$ Category:**
    
    - _Encoder Input:_ Query text or item text.
        
    - _Decoder Output:_ **Category tokens/labels** (to anchor semantic hierarchy and relevance).
##### Stage 2: Co-Occurrence Synchronization (Mutual Prediction)

Stage 2 trains on historical query-item interaction pairs (ignoring user features) to inject collaborative relevance:

- **Forward Tasks:** Query text (or Query SID) $\rightarrow$ Decoder outputs a **clicked/purchased Item SID** (or item text).
    
- **Reverse Tasks:** Item text (or Item SID) $\rightarrow$ Decoder outputs a **co-occurring Query SID** (or query text).
##### Stage 3: User Personalization Modeling (Matches Online Inference)

Stage 3 introduces the full user context and matches the exact production serving format:

- **Encoder Input:** Concatenated user and query context:
    
    $$\mathbf{X}_u = \big[\text{uid},\; q,\; \text{SID}_q,\; \text{Seq}_q,\; \text{Seq}_{\text{short}},\; \text{Seq}_{\text{long}}^{\text{Emb}},\; U\big]$$
    
    _(behavior-constructed user ID, current query text, query SID, recent query SIDs, recent clicked item SIDs, compressed long-term behavior embeddings, and user profile)_.
    
- **Decoder Output (Training Target):** The **single target Item SID** (e.g., 5 discrete tokens) that the user clicked or purchased.

#### 2.5  Adaptive Reward Modeling with Hybrid Ranking
It is the post-training preference alignment stage that bridges the gap between pure generative next-token prediction and real-world e-commerce business objectives (click-through rate, conversion rate, GMV, and strict query-item relevance).

##### i. Multi-Aspect Adaptive Reward Modeling
OneSearch trains a multi-task **Personalized Reward Model** over 6 hierarchical search engagement tiers ($\text{Impression/Skip} < \text{Click} < \text{Long-Stay/Detail View} < \text{Add-to-Cart} < \text{Search Order} < \text{Repeat/High-Value Order}$) alongside an offline LLM-distilled semantic relevance score $S_{\text{Rel}}(q, v)$. 

For any candidate item $v$ generated for query $q$ and user $u$, the Reward Model predicts:

- $\hat{p}_{\text{CTR}}(u, q, v)$: Predicted click-through rate
    
- $\hat{p}_{\text{CVR}}(u, q, v)$: Predicted post-click conversion rate
    
- $\hat{p}_{\text{CTCVR}}(u, q, v)$: Predicted click-and-conversion rate ($\hat{p}_{\text{CTR}} \times \hat{p}_{\text{CVR}}$)
    
- $S_{\text{Rel}}(q, v)$: Query–item semantic relevance score

	As opposed to a fixed global linear combination across all searches, the reward aggregation **adapts dynamically to the query and user context** (e.g., query specificity/head-vs-tail type and user purchasing power/intent stage): $$R(u, q, v) = w_{\text{rel}}(q) \cdot S_{\text{Rel}}(q, v) + w_{\text{ctr}}(u, q) \cdot \hat{p}_{\text{CTR}}(u, q, v) + w_{\text{ctcvr}}(u, q) \cdot \hat{p}_{\text{CTCVR}}(u, q, v)$$
- For **broad/exploratory queries** (e.g., _"summer dress"_), weights shift toward CTR and visual/style diversity to capture browsing engagement.
    
- For **high-intent/specific queries** (e.g., _"iPhone 16 Pro 256GB black"_), weights shift heavily toward **pCTCVR and strict relevance $S_{\text{Rel}}$** to prevent clickbait items from outranking exact matches.

##### ii. Hybrid Ranking Pair Construction (Multi-Source Preference Pairs)
During on-policy beam search rollout ($N$ candidate 5-token Semantic IDs generated per `(user, query)`), OneSearch constructs preference pairs $(y_w, y_l)$ using a **Hybrid Ranking** strategy that combines **both coarse cross-cluster comparisons and fine-grained intra-cluster comparisons**, as well as **listwise/pairwise margin weighting**:

- **Cross-Prefix Pairs (Coarse Semantic / Category Differentiation):**
    
    - Pairs items with **different RQ prefixes** ($s_1, s_2, s_3$ differ)—for example, an exact-match product vs. a tangentially related accessory or off-topic popular item generated by the beam search.
        
    - **Teaches the model:** High-level query-item relevance and macro-intent routing at the early decoding steps ($t = 1, 2, 3$).
        
- **Same-Prefix / Intra-Leaf Pairs (Fine-Grained Attribute & Conversion Differentiation):**
    
    - Pairs items that share the **exact same RQ prefix** $(s_1, s_2, s_3)$—and sometimes even share the first OPQ token $o_1$—differing only in their final OPQ variant tokens $(o_1, o_2)$ (e.g., the same shoe model from a high-converting flagship store vs. an overpriced or low-rated seller).
        
    - **Teaches the model:** Fine-grained conversion optimization (`pCTCVR`), store quality, and price-tier discrimination at the final decoding steps ($t = 4, 5$).
        
- **Margin-Aware / Listwise-Informed Pairwise Loss:**
    
    - Rather than treating a massive reward gap ($R(y_w) - R(y_l) = 0.8$) identically to a tiny noisy gap ($R(y_w) - R(y_l) = 0.02$), OneSearch incorporates reward-margin scaling into the preference optimization objective (extending standard DPO with adaptive margin/temperature scaling $\Delta R = R(y_w) - R(y_l)$) so stronger preference signals drive larger gradient updates while ambiguous pairs are damped

In short, **Adaptive Reward Modeling** ensures the optimization target matches the true multi-objective economics of e-commerce search, while **Hybrid Ranking** structures the preference pairs across the 5-token RQ-OPQ hierarchy so the decoder learns _both_ what product category to retrieve (tokens 1–3) and which exact SKU/seller converts best (tokens 4–5).

#### 2.6  Online user feedback

To close that loop, **real online user feedback** from live A/B serving is fed back into the post-training pipeline through **three distinct mechanisms**:

1. OneSearch logs these real-world outcomes and constructs **ground-truth online preference pairs $(y_w^{\text{online}}, y_l^{\text{online}})$** directly from live traffic, and these real online interaction pairs are mixed directly with the Reward-Model-scored beam-search pairs during DPO/preference training.

2. OneSearch streams **fresh online exposure and conversion logs** from the generative policy back into the Reward Model's training pipeline to refine Multi-Task Funnel Heads (`pCTR`, `pCVR`, `pCTCVR`).

3. OneSearch formalizes **Reinforcement Learning from User Feedback (RLUF)** via **Gradient-Bounded Policy Optimization (GBPO)**: $$A_i = \frac{R_{\text{online}}(u, q, v_i) - \mu_{\text{group}}}{\sigma_{\text{group}}}$$ to update the decoder's token log-probabilities $\log \pi_\theta(\text{SID}(v_i) \mid q, \mathcal{H}_u)$  directly using these live advantage signals.
## 3. OneRec vs. OneSearch - Five Key Architectural & Methodological Differences

##### 3.1 Session-Level Slate Generation vs. Query-Constrained SKU Generation

**OneRec** generates a **coherent sequence of $m$ videos in one pass** ($3m$ tokens total). Because short-video feeds depend heavily on session pacing, topic diversity, and intra-slate transitions, the decoder uses causal self-attention across previously generated items in the same session so video $v_2$ is conditioned on video $v_1$.

**OneSearch** generates **individual 5-token SKU identifiers** conditioned on an explicit query $q$. In search, strict relevance to $q$ overrides intra-slate storytelling, and generated SIDs must correspond to valid, purchasable products—requiring a **Trie-constrained beam search** over valid catalog 5-tuples rather than free-form session generation.

##### 3.2 Balanced K-Means (3 Tokens) vs. NER-Enhanced Hybrid RQ-OPQ (5 Tokens)

**OneRec** prioritizes coarse-to-fine semantic grouping across visual/audio modalities and enforces uniform bucket utilization via **Residual Balanced K-Means** ($L=3$).

**OneSearch** introduces **NER Core Keyword Enhancement** to tackle the query–title asymmetry and appends **2 orthogonal OPQ tokens** $(o_1, o_2)$ to encode residual attribute variations (e.g. color, size, or seller tier etc.)

##### 3.3 Cross-Scenario History Splitting (Mu-Seq) vs. Engagement-Tier Splitting

**OneRec** splits a single domain's watch history by **recency and engagement strength**

**OneSearch** splits history across **two distinct product surfaces (Search vs. Recommendation Feed)** and uses **query-conditioned SIM retrieval** on the long-term views.

##### 3.4 Relevance Guardrails in Representation & Reward

In **OneRec**, if the generator recommends an unexpected video that the user ends up watching, that serendipity is rewarded. Consequently, its tokenizer needs only $\mathcal{L}_{\text{I2I}}$ + captioning, and its RM optimizes pure engagement (watch time, likes, follows).

In **OneSearch**, recommending a high-CTR clickbait item that violates the user's query (e.g., showing a phone case for a phone query) destroys search trust. OneSearch therefore injects **LLM-distilled relevance supervision at two stages**: first inside the BGE alignment loss ($\mathcal{L}_{\text{rel}}$) so irrelevant items don't share Semantic IDs with the query, and second inside the **Adaptive Reward Model** ($w_{\text{rel}}(q) \cdot S_{\text{Rel}}$) where strict queries receive heavy relevance penalties.

##### 3.5 Hybrid Prefix-Aware Preference Optimization

**OneRec's IPA** contrasts whole candidate sessions ($y_w$ vs. $y_l$) drawn from beam rollouts.

**OneSearch's Hybrid Ranking** explicitly partitions beam-search preference pairs into **cross-prefix pairs** (differing in RQ tokens $s_1\text{–}s_3$, teaching macro category/query relevance) and **same-prefix / intra-leaf pairs** (sharing $s_1\text{–}s_3$ and differing only in OPQ tokens $o_1\text{–}o_2$, teaching SKU-level conversion rate `pCTCVR` and store quality). This ensures gradient updates calibrate all 5 decoding steps evenly rather than only penalizing early token errors.





