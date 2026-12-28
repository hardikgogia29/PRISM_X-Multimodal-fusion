# PRISM-X: Multimodal Financial Fusion, Reliability-Gated Attention & GRPO Post-Training

> **Code-Only Release:** No raw datasets, derived parquet files, model checkpoints, or training logs are included in this repository due to third-party data licensing restrictions. All scripts expect paths to locally prepared datasets and checkpoints.

PRISM-X is a research codebase for aligning heterogeneous financial modalities (**Price**, **Fundamentals**, **ESG**, **SEC 10-K filings**, and **News**) into an LLM's embedding space (`DeepSeek-R1-Distill-Llama-8B`) and optimizing a differentiable, hierarchical routing graph alongside the LLM via **Group Relative Policy Optimization (GRPO)**. It also includes the standalone **Reliability-Gated Transformer (RGT)** for tabular learning under structured Missing Not At Random (MNAR) conditions.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Enc["Unimodal Encoders (768-d)"]
        P["Price (LSTM + Momentum BN)"]
        F["Fundamentals (TabResNet + MAE)"]
        E["ESG (RGT)"]
        S["SEC 10-K (FinBERT / CM-MAE)"]
        N["News (ALSTM Sequence)"]
    end

    subgraph Align["Residual Alignment (768-d -> 4096-d)"]
        PR["ResidualProjectors + 18 Missing Tokens"]
    end

    subgraph Agent["Coupled Policy (GRPO)"]
        TG["TraversalGraph (18 leaves -> 5 complex -> root)"]
        LLM["DeepSeek-R1-Distill-Llama-8B + LoRA (r=64)"]
    end

    P & F & E & S & N --> PR --> TG --> LLM
    LLM -- "h_query (detached grad splice)" --> TG
    LLM --> OUT["Reasoning Trace + Structured XML Decisions"]
```

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `data_pipeline/` | DuckDB point-in-time alignment across 636K+ company-year pairs (`alignment.py`, `phase1_data_alignment.py`, `dataset_alignment_stats.py`, `compile_index.py`, `check_esg.py`). |
| `models/` | Unimodal encoder definitions & ablations (`encoders.py`, `fund_enc.py`, `price_enc.py`, `fund_enc_ablation.py`) plus the standalone **Reliability-Gated Transformer** (`rgt_model.py`). |
| `traversal/` | Query-conditioned hierarchical concept tree (`agent.py`: `TraversalGraph`, `BanTagsLogitsProcessor`, 3-tier XML parser) and offline synthetic query generator (`query_engine.py`, 43K multi-task samples). |
| `train/` | Two-stage LLM post-training: supervised warm-start (`sft_train.py`) and decoupled GRPO (`grpo_train.py`) with Trust Region Annealing, clamped exponential KL, asymmetric PPO clipping, and `h_query` gradient splicing. |
| `evaluation/` | Out-of-sample query backtest harness (`backtest_oos.py`), heuristic baselines (`run_baselines.py`), and portfolio optimization utilities (`test_hrp.py`, `test_mvo.py`). |

---

## Key Technical Highlights & Reported Results

### 1. Reliability-Gated Transformer (`models/rgt_model.py`)
A lightweight (**14,401 parameters**, `1.16 ms` inference at batch size 1024) dual-stream attention architecture that conditions its reliability gate $R = \sigma(Q K_{\text{rel}}^\top / \sqrt{d_h})$ on subpopulation missingness priors $P(\text{missing} \mid \text{subpopulation})$.

| Benchmark | RGT (Ours) | MFAN | LightGBM | TabResNet | FT-Transformer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OpenML Adult — 70% MNAR** (5-seed AUROC) | **0.7529 ± 0.0075** | 0.7440 | 0.6808 | 0.6740 | 0.6684 |
| **PhysioNet-2012 ICU Mortality** (Test AUROC) | **0.8518** | 0.8448 | 0.8495 | 0.8506 | 0.8472 |
| **ESG 3-Yr Avg Rank IC** (15 seeds, 2021–2023) | **+0.0556 ± 0.0121** | +0.0544 | — | — | +0.0137 |

### 2. Residual Contrastive + Reconstruction Alignment (768-d → 4096-d)
Adding linear residual connections and an inverse reconstruction decoder (`λ_align = 1.0`, `λ_recon = 10.0`) prevented feature collapse when mapping frozen unimodal encoders into DeepSeek-R1's 4096-d space, achieving **>0.99 reconstruction cosine similarity** across all 7 channels (`fund: 0.9990`, `esg: 0.9920`, `price: 0.9942`, `news: 1.0000`, `sec_biz: 0.9952`, `sec_risk: 0.9967`, `sec_mda: 0.9929` after zero-norm filtering). On Fundamentals specifically, pure contrastive projection degraded downstream Rank IC by 31.6%; residual reconstruction retained 99.86%.

### 3. GRPO Stabilization & Trust Region Annealing (`train/grpo_train.py`)
Jointly optimizing LoRA adapters (`lr = 1e-6` → `1e-5`) and a continuous routing tree (`graph_lr = 3e-4` → `1e-3`) suffered from KL explosions, UTF-8 BPE mojibake collapse, and reference-policy lock-in. Stabilization combined:
- **4-Phase Trust Region Annealing** modulating per-epoch reference update frequency (`num_samples: 50 → 100`) and relative step-offset entropy decay, reducing format failures from **44.0% (Ep 0) to 8.5% (Ep 33)**.
- **Clamped Exponential KL + Asymmetric PPO Clipping** (`ε_pos = 0.08–0.50`, `ε_neg = 0.05`) + detached `h_query` gradient splicing, eliminating step-loss spikes from **>176K to 0.027** (avg non-zero loss).
- **BPE-Safe Entity Anonymization** (random 3-digit IDs `100–999`) and `BanTagsLogitsProcessor` (first 40 tokens).

### 4. Unimodal Encoder Highlights
- **Price (`ALSTM + Momentum BN`):** `+0.1837` Val Rank IC
- **Fundamentals (`TabResNet + MAE`):** `86.1%` sector accuracy, `+0.1157` Val Rank IC
- **ESG (`RGT-Optimal`):** `+0.1001` Val Rank IC
- **SEC 10-K (`FinBERT + CM-MAE / H-SRE`):** `0.9306` reconstruction $R^2$, `+0.0871` Rank IC (Hyperbolic H-SRE, `p = 0.007`)
- **News (`ALSTM Sequence`):** `+0.0796` Val Rank IC (`p = 0.015`, density $R^2 = 0.831$)

---

## Methodological Notes & Known Limitations

- **Hardcoded Paths:** Training and alignment scripts reference the original research environment paths; update path constants before running locally.
- **Evaluation Harness Audit:** In `evaluation/backtest_oos.py`, `company_data` is sorted descending by forward return before constructing `dummy_ids` and `leaves_list` (training data in `query_engine.py` is confirmed unsorted, `corr(pos, fwd_return) = -0.00016` across 43,000 samples). Candidate ordering should be shuffled *after* computing ground-truth labels and quarterly returns should be annualized by `√4` rather than `√252` before reporting final portfolio Sharpes.
- **Open Ablations:** Formal graph ablations (Flat Concat + LLM, Uniform Composition Weights, Fixed Reference without Trust Region Annealing) and execution-friction modeling (transaction costs, borrow fees) remain future work.

---

## License

Code is shared for research and portfolio review. No underlying financial, news, SEC, or clinical datasets are redistributed.
