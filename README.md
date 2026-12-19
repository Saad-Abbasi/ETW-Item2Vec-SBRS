![ETW-Item2Vec: Event- and Time-Weighted Item Embeddings for Lightweight Session-Based Recommendation](assets/etw-item2vec-banner.png)

# ETW-Item2Vec: Event- and Time-Weighted Item Embeddings for Lightweight Session-Based E-Commerce Recommendation

Official reproducible code repository for **"Event- and Time-Weighted Item Embeddings for Lightweight Session-Based E-Commerce Recommendation"**.

## Overview
**ETW-Item2Vec** is a lightweight, **user-ID-free** session-based e-commerce recommendation framework that incorporates:
1. **Event-Intent & Exponential Temporal Pair Weighting** during Skip-gram with Negative Sampling (SGNS) training:
   $$w_{mn} = \alpha(e_m)\,\alpha(e_n)\,\exp\!\left(-\frac{|t_m - t_n|}{\tau}\right)$$
2. **Recency- and Event-Aware Session Aggregation** with L2-normalized cosine-similarity full-catalog ranking at inference time.

## Verified Results on REES46 (`2019-Oct.csv`, Leak-Free Chronological Split)
- **Chronological Split:** `85,003` train / `17,773` validation / `17,464` test sessions (`19,719` train-only item vocabulary; `user_id` strictly excluded).
- **Validation-Tuned Hyperparameters:** $\alpha = (\text{view}=1.0, \text{cart}=2.0, \text{purchase}=3.0)$, $\tau = 300.0\text{ s}$.
- **Single-Target Evaluation:** Programmatically verified `HR@K == Recall@K`.

| Model | HW | HR@10 / Rec@10 | MRR@10 | NDCG@10 | HR@20 / Rec@20 | MRR@20 | NDCG@20 | Train (s) | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S-POP` | CPU | 0.3760 | 0.2775 | 0.3017 | 0.3948 | 0.2788 | 0.3065 | 0.3 | 0.08 |
| `Session-Item-KNN` | CPU | 0.2731 | 0.1175 | 0.1540 | 0.3639 | 0.1237 | 0.1769 | 3.7 | 19.52 |
| `Item2Vec (Plain)` | CUDA | 0.4276 | 0.2747 | 0.3111 | 0.5085 | 0.2803 | 0.3315 | 10.5 | 5.05 |
| **`ETW-Item2Vec (Full)`** | **CUDA** | **0.4396** | **0.2684** | **0.3092** | **0.5313** | **0.2747** | **0.3323** | **10.2** | **5.05** |
| `GRU4Rec` | CUDA | 0.4277 | 0.2361 | 0.2812 | 0.5223 | 0.2427 | 0.3051 | 43.9 | 10.28 |
| `SASRec` | CUDA | 0.4408 | 0.2459 | 0.2917 | 0.5389 | 0.2526 | 0.3165 | 111.2 | 10.45 |

## How to Reproduce (Google Colab T4 GPU)
1. Open `ETW_Item2Vec_Full_Experiments.ipynb` in **Google Colab** (`Runtime -> Change runtime type -> T4 GPU`).
2. Download the public **REES46 Multi-Category E-Commerce Behavior** dataset (`2019-Oct.csv`) from Kaggle (`mkechinov/ecommerce-behavior-data-from-multi-category-store`) using your Kaggle API token (`kaggle.json`) or Google Drive.
3. Click **Runtime -> Run all** to reproduce Tables I–IV, all 5 ablations, and the 3-seed paired t-test (`seeds = 42, 100, 2026`).

## Repository Structure
- `ETW_Item2Vec_Full_Experiments.ipynb` — Complete end-to-end preprocessing, validation tuning, ablations, baselines (`S-POP`, `Session-Item-KNN`, `Item2Vec`, `GRU4Rec`, `SASRec`), and evaluation notebook.
- `requirements.txt` — Python library dependencies.

## License
MIT License — free for academic and research reproducibility.
