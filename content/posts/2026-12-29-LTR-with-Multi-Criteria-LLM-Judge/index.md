---
title: Learning to Rank with Multi-Criteria LLM-Judge Annotations
date: 2026-12-29T12:00:14-08:00
tags:
  - LTR
  - LLM-as-a-judge
  - IR
  - MAP
  - NDCG
categories:
  - Retrieval & Ranking
math: true
draft: false
meta:
  authors:
    - Naghmeh Farzi et al.
  venue: SIGIR
  url: https://dl.acm.org/doi/10.1145/3805712.3809580
  year: 2026
  month: 7
  rating: 3
---
{{< paper >}}

## 1. Summary

Multi-Criteria-L2R leverages Multi-Criteria LLM-Judge to generate grades on the four complementary dimensions **(Exactness, Coverage, Topicality, and Contextual Fit)**, serve the grades as effective ranking features alongside the original system’s retrieval score for learning-to-rank (L2R).  Evaluated using manual relevance labels from TREC DL 2019, DL 2020, and DL 2023, the treatment sees improvements ranging from **14% to 36%** in **NDCG@20** across diverse IR systems. 

For weaker and mid-tier systems (0–50%), LLM criterion grades—especially **Contextual Fit** (and **Exactness** for `LLaMA-3.3-70B`)—frequently become the most important features, surpassing.

For strong systems (75–100%), **`OrigScore` dominates** in most folds, while the LLM grades act as complementary signals.
## 2. Method
![](Multi-Criteria-L2R%20pipeline.png)
Given any first-stage IR system's retrieved candidates and original score (`OrigScore`), the approach adds four zero-shot, point-wise LLM-judge grades (each scored `0–3`) as features:

- **Exactness:** How precisely the passage answers the query.
    
- **Topicality:** Whether the passage is about the same subject as the whole query (not just one word).
    
- **Coverage:** How much of the passage is dedicated to the query and related topics.
    
- **Contextual Fit:** Whether the passage provides relevant background or context.
    
These 5 features (`OrigScore` + 4 criterion grades) are Z-score normalized and fed into **RankLips** (a linear listwise L2R model optimized via coordinate ascent for MAP). Critically, human TREC relevance labels serve _only_ as the training supervision and evaluation gold standard, avoiding the circularity of using an LLM judge to evaluate a system that already uses that same judge's outputs.

![](Prompt.png)
## 3. Key Points

####  3.1 The system grouping

Each TREC DL dataset is a collection of dozens of different systems ("runs") submitted by participating research groups that year:

- **DL 2019:** 36 systems
- **DL 2020:** 59 systems
- **DL 2023:** 35 systems
 
 The authors compute each system's **original `NDCG@20`** score (using the official TREC manual relevance labels), sort the systems from worst to best within that dataset, and slice that sorted list into six **percentile buckets**:
 
 - **5–25%:** bottom quartile (weak baselines)
- **25–50%:** lower mid-tier (lower inter-quartile range)
- **50–75%:** upper mid-tier (upper inter-quartile range)
- **75–95%:** strong systems
- **95–100%:** the very top-performing runs in that dataset

It lets them study how the improvements vary on different groups.

#### 3.2 RankLips / binary-MAP

The authors deliberately pick a very simple linear model (**RankLips** with coordinate ascent) and optimize **binary MAP** even though they evaluate on **graded `NDCG@20`**.

With only 5 features (all Z-score normalized per training fold) and small query sets (25–54 queries per TREC DL collection), a low-capacity linear model directly optimizing a ranking metric is far less prone to overfitting than a GBDT like LambdaMART or a neural ranker, and it produces directly interpretable feature weights for their percentile analysis.

Also, the paper binarizes the `0–3` TREC relevance labels before training because RankLips optimizes MAP, which requires binary labels and MAP's smoother objective surface tends to yield the best downstream results.

Although the class labels are **binarized** in the training because RankLips optimizes MAP, the original graded `0–3` TREC labels are used directly (unbinarized) in the evaluation using `NDCG@20`.

RankLips is a linear scoring model—it outputs a **continuous score** for each candidate document:
$$s(q, d) = w_0 \cdot \text{OrigScore} + w_1 \cdot \text{Exactness} + w_2 \cdot \text{Topicality} + w_3 \cdot \text{Coverage} + w_4 \cdot \text{Contextual Fit}$$
At training time, it **directly maximizes $\text{MAP}(\mathbf{w})$** as a function of the linear feature weights $\mathbf{w} = (w_0, w_1, w_2, w_3, w_4)$. It uses **coordinate ascent**: it holds all weights fixed except one (say $w_j$), does a 1D line search to find the value of $w_j$ that produces the highest $\text{MAP}$ on the training fold, moves to the next feature weight, and repeats across mini-batches with random restarts.

At inference time, it uses those learned weights to compute a continuous weighted sum and **sort** the candidate documents.

#### 3.3 **Binary MAP** (Mean Average Precision)
is the standard ranking metric that assumes every document has a binary label: **relevant (`1`)** or **not relevant (`0`)**. It is calculated in two steps:

##### a. Average Precision (AP) for a Single Query

Sort the retrieved documents in descending order by the model's continuous score $s(q, d)$. Then walk down the list and compute the precision at every rank $k$ where a **relevant** document (`1`) appears, and average those precision values over all relevant documents $R_q$ for that query:

$$\text{AP}(q) = \frac{1}{\vert{}R_q\vert{}} \sum_{k=1}^{N} P@k \cdot \mathbb{1}[y_k = 1]$$

where:

- $P@k = \frac{\text{number of relevant docs in top } k}{k}$
    
- $\mathbb{1}[y_k = 1]$ is `1` if the document at rank $k$ is relevant, and `0` otherwise.
    
**Quick example:** Suppose a query has 3 relevant documents, and the model places them at ranks **1, 3, and 6**:

- Rank 1: $P@1 = 1/1 = 1.00$
    
- Rank 3: $P@3 = 2/3 \approx 0.67$
    
- Rank 6: $P@6 = 3/6 = 0.50$
    
- $\text{AP}(q) = \frac{1.00 + 0.67 + 0.50}{3} \approx 0.72$
##### b. Mean Average Precision (MAP) Across All Queries

Average $\text{AP}(q)$ across all queries $Q$ in the training fold:

$$\text{MAP} = \frac{1}{\vert{}Q\vert{}} \sum_{q \in Q} \text{AP}(q)$$


