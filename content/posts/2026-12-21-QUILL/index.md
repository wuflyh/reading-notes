---
title: |-
  QUILL: Query Intent with Large Language Models using Retrieval
  Augmentation and Multi-stage Distillation
date: 2026-12-21T09:39:19-08:00
tags:
  - Distillation
  - Search
  - Query-understanding
categories:
  - Retrieval & Ranking
math: true
draft: false
meta:
  authors: [Krishna Srinivasan et al.]
  venue: "EMNLP"
  url: "https://arxiv.org/abs/2210.15718"
  year: 2022
  month: 10
  rating: 3
---
{{< paper >}}

## 1. Summary

QUILL solves a core production search bottleneck: how to give a tiny, low-latency **query-only** classifier the contextual understanding of a massive **retrieval-augmented LLM** without paying the latency or compute cost of retrieval at serving time.

QUILL formulates QI as discrete **text classification** across two benchmarks:

- **EComm:** Binary classification (transactional / e-commerce intent vs. not).
    
- **ORCAS-I:** 5-class single-label classification (mapping queries to 5 discrete intent categories).

QUILL combines **Retrieval Augmentation (RA)** with **Multi-stage Distillation**:

- **Retrieval-Augmented LLM ("Professor")**: a finetuned mT5-based model that concatenates the **titles and URLs of the top-$k$ retrieved documents** directly with the original query as input

- **Two-Stage Distillation (Professor $\rightarrow$ Teacher $\rightarrow$ Student)**
	- **Stage 1 (Professor $\rightarrow$ Teacher):** The RA Professor labels a smaller subset of unlabeled queries to train a non-retrieval-augmented **QUILL Teacher** model.
    
	- **Stage 2 (Teacher $\rightarrow$ Student):** The QUILL Teacher then runs over the full unlabeled query set to distill into a fast, lightweight **4-layer encoder-only Student** model suitable for production serving.

Finally, the 2-stage distillation pipeline beats both direct 1-stage distillation from the Professor and standard non-RA Teacher distillation, while saving substantial compute.
## 2. Method
![](QUILL-architecture.png)
##### Retrieval Augmented (RA) LLM ("Professor")
Rather than using complex architectures like Fusion-in-Decoder, the author concatenates the titles / urls of the retrieved top-k documents with the original query as the input, follows T5's encoder-decoder text-to-text format, outputs class labels to finetune the mT5 model (T5's architecture, with GeGLU nonlinearities and mC4 pretraining across 101 languages).

##### Stage 1: distill Professor RA LLM into a Teacher LLM without RA
Run the RA Professor over a smaller unlabeled subset (e.g., 2M queries) and predicts soft class probabilities/logits over the intent classes on that unlabeled subset. Train the Teacher LLM that has the **same capacity and architecture** (mT5-Base) on the distilled subset using only the raw query as input. The loss function is **soft-label cross-entropy**, which yields the exact same gradients as **forward KL divergence** $D_{\text{KL}}(p \,\Vert{}\, q_\theta)$.

$$\mathcal{L}_{\text{Stage 1}}(\theta) = -\sum_{c=1}^{C} p(c \mid x_{\text{RA}}) \log q_\theta(c \mid x_{\text{query}})$$

_(with optional temperature scaling $\tau$ and $\tau^2$ gradient-magnitude normalization if $\tau > 1$ is applied)_

- **$x_{\text{RA}}$:** The full input given to the frozen **Professor** (`query + top-k titles + URLs`, plus `ExpandTerms` for EComm).
    
- **$x_{\text{query}}$:** The query-only input given to the **Teacher** (dropping all retrieval features).
    
- **$p(c \mid x_{\text{RA}})$:** The Professor's predicted probability distribution (soft labels) over the $C$ intent classes ($C = 2$ for EComm; $C = 5$ for ORCAS-I).
    
- **$q_\theta(c \mid x_{\text{query}})$:** The Teacher's predicted probability distribution over the same $C$ classes, parameterized by $\theta$.

##### Stage 2: distill Teacher LLM without RA into a **lightweight Student** model
The non-RA **QUILL Teacher** runs inference over the **full unlabeled query corpus** using only the raw query text as input (no retrieval calls, short sequence length). The student, a compact **4-layer encoder-only model**,  is trained directly on the Teacher's annotated full unlabeled dataset so it can serve live search traffic at billion-scale with low latency.
## 3. Key Mathematical Formulations

##### Soft-label cross-entropy

Let $p = \text{softmax}(z_P / \tau)$ be the probability distribution output by the frozen Professor for query $q$ (with retrieved URLs/titles) at temperature $\tau$, and let $q_\theta = \text{softmax}(z_T / \tau)$ be the Teacher's distribution given _only_ the query $q$.

Soft-label cross-entropy (which has the exact same gradient as forward KL divergence $D_{\text{KL}}(p \,\Vert{}\, q_\theta)$) matches the full distribution $p$:

$$\mathcal{L}_{\text{soft}}(\theta) = -\tau^2 \sum_{c} p(c) \log q_\theta(c)$$

The loss gradient with respect to $z_T$ (via the standard $\tau^2$ scaling to preserve gradient magnitude) is:

$$\frac{\partial \mathcal{L}_{\text{soft}}}{\partial z_T} = \tau (q_\theta - p)$$
Divide both the teacher's logits $z_P$ and student's logits $z_T$ by a **temperature** $\tau > 1$ before taking the softmax:

$$p_i = \frac{\exp(z_{P,i} / \tau)}{\sum_j \exp(z_{P,j} / \tau)}, \qquad q_i = \frac{\exp(z_{T,i} / \tau)}{\sum_j \exp(z_{T,j} / \tau)}$$

Raising $\tau$ softens the probability distribution so that small differences between non-argmax classes become visible to the student. However, **dividing logits by $\tau$ shrinks the backpropagated gradients by a factor of $1/\tau^2$**. Hence  $\mathcal{L}_{\text{soft}}$ multiplies **$\tau^2$**  to keeps the gradient scale of $\mathcal{L}_{\text{soft}}$ roughly invariant to $\tau$.

The induction starts from the unscaled soft-label cross-entropy loss with temperature $\tau$:

$$\mathcal{L} = -\sum_{k=1}^{C} p_k \log q_k$$

where:

- $p_k$ is the frozen Professor's probability for class $k$ (constant with respect to $z_T$),
    
- $q_k = \frac{\exp(z_{T,k} / \tau)}{\sum_{j=1}^{C} \exp(z_{T,j} / \tau)}$ is the Teacher's softmax probability for class $k$.


To find $\frac{\partial \mathcal{L}}{\partial z_{T,i}}$, apply the chain rule through the scaled logit $s_i = \frac{z_{T,i}}{\tau}$:

$$\frac{\partial \mathcal{L}}{\partial z_{T,i}} = \frac{\partial \mathcal{L}}{\partial s_i} \cdot \frac{\partial s_i}{\partial z_{T,i}} = \frac{1}{\tau} \frac{\partial \mathcal{L}}{\partial s_i}$$
###### Step 1: Differentiate the Softmax
With $q_k = \frac{e^{s_k}}{Z}$ where $Z = \sum_{j} e^{s_j}$, the partial derivative $\frac{\partial q_k}{\partial s_i}$ splits into two cases:

- **When $k = i$:**
    
    $$\frac{\partial q_i}{\partial s_i} = \frac{e^{s_i} Z - e^{s_i} e^{s_i}}{Z^2} = q_i - q_i^2 = q_i(1 - q_i)$$
    
- **When $k \neq i$:**
    
    $$\frac{\partial q_k}{\partial s_i} = \frac{0 \cdot Z - e^{s_k} e^{s_i}}{Z^2} = -q_k q_i$$
    

Combined using the Kronecker delta $\delta_{ki}$ ($1$ if $k=i$, $0$ otherwise):

$$\frac{\partial q_k}{\partial s_i} = q_k(\delta_{ki} - q_i)$$
###### Step 2: Substitute into $\frac{\partial \mathcal{L}}{\partial s_i}$
$$\frac{\partial \mathcal{L}}{\partial s_i} = -\sum_{k=1}^{C} p_k \frac{\partial \log q_k}{\partial s_i} = -\sum_{k=1}^{C} \frac{p_k}{q_k} \frac{\partial q_k}{\partial s_i}$$

Plug in $\frac{\partial q_k}{\partial s_i} = q_k(\delta_{ki} - q_i)$:

$$\frac{\partial \mathcal{L}}{\partial s_i} = -\sum_{k=1}^{C} \frac{p_k}{q_k} \cdot q_k(\delta_{ki} - q_i) = -\sum_{k=1}^{C} p_k(\delta_{ki} - q_i)$$

Split the sum:

$$\frac{\partial \mathcal{L}}{\partial s_i} = -\underbrace{\sum_{k=1}^{C} p_k \delta_{ki}}_{p_i} + q_i \underbrace{\sum_{k=1}^{C} p_k}_{1} = q_i - p_i$$
###### Step3: Multiply by $\frac{\partial s_i}{\partial z_{T,i}} = \frac{1}{\tau}$
$$\frac{\partial \mathcal{L}}{\partial z_{T,i}} = \frac{1}{\tau}(q_i - p_i)$$
###### Step4: First-Order Taylor Expansion ($\exp(x) \approx 1 + x$)
When the temperature $\tau$ is large relative to the magnitude of the logits ($\tau \gg \vert{}z_i\vert{}$), the ratio $z_i / \tau$ is close to $0$.

Using the Taylor series $e^x = 1 + x + \frac{x^2}{2!} + \dots$ and dropping second-order and higher terms gives:

$$\exp\!\left(\frac{z_{T,i}}{\tau}\right) \approx 1 + \frac{z_{T,i}}{\tau}, \qquad \exp\!\left(\frac{z_{P,i}}{\tau}\right) \approx 1 + \frac{z_{P,i}}{\tau}$$
###### Step5: Zero-Mean Logits ($\sum_{j=1}^C z_j = 0$) simplifies the denominator
Substitute the same first-order expansion into the softmax denominator:

$$\sum_{j=1}^{C} \exp\!\left(\frac{z_{j}}{\tau}\right) \approx \sum_{j=1}^{C} \left(1 + \frac{z_{j}}{\tau}\right) = C + \frac{1}{\tau}\sum_{j=1}^{C} z_{j}$$

Assuming the logits for each sample are **zero-centered** ($\sum_{j=1}^C z_{T,j} = 0$ and $\sum_{j=1}^C z_{P,j} = 0$—which doesn't change softmax outputs because softmax is shift-invariant), the sum drops out and the denominator becomes simply **$C$** (the number of classes):

$$\sum_{j=1}^{C} \exp\!\left(\frac{z_{j}}{\tau}\right) \approx C$$
###### Step6: Combine the Terms
Plugging the approximated numerator and denominator back into $q_i - p_i$:

$$q_i - p_i \approx \frac{1 + z_{T,i}/\tau}{C} - \frac{1 + z_{P,i}/\tau}{C}$$

The $\frac{1}{C}$ terms cancel out:

$$\frac{1}{C} - \frac{1}{C} + \frac{z_{T,i} - z_{P,i}}{C\tau} = \frac{z_{T,i} - z_{P,i}}{C\tau}$$
Plug that back into the gradient you derived in the previous turn:

$$\frac{\partial \mathcal{L}}{\partial z_{T,i}} = \frac{1}{\tau}(q_i - p_i) \approx \frac{1}{C\tau^2}(z_{T,i} - z_{P,i})$$
Two immediate consequences follow:

1. **Gradient shrinkage:** The raw gradient scales as $1/\tau^2$. Multiplying the loss by $\tau^2$ keeps the gradient magnitude roughly constant as you vary $\tau$.
    
2. **Equivalence to logit MSE:** $\frac{1}{C}(z_{T,i} - z_{P,i})$ is the exact gradient of $\frac{1}{2C}\sum_i (z_{T,i} - z_{P,i})^2$. So at high temperature, soft-label cross-entropy / forward KL is essentially **matching centered logits under MSE**.
