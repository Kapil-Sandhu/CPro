# MSMT — Multi-Scale Momentum Transformer for BTC Direction Forecasting

A single-notebook, end-to-end research pipeline that predicts short-term Bitcoin momentum direction (Bull / Skip / Bear) from multi-timeframe order-flow and technical features, using a custom Transformer architecture with regime-aware gating. Built and trained on Kaggle (dual T4 GPU).

---

## 🎯 What This Project Does

Rather than predicting raw price, the model classifies whether a detected market "event" is likely to resolve as a **bullish breakout**, a **bearish breakdown**, or **no meaningful momentum** — then attaches a continuous **strength score** to that call. Events are detected with a CUSUM filter, and ground-truth labels come from a Triple-Barrier method, both standard techniques from quantitative finance for turning noisy tick data into a clean, non-overlapping training signal.

The model itself (MSMT) fuses four timeframes — 1-minute, 5-minute, 15-minute, and 1-hour — through independent Transformer encoders, combines them with a cross-timeframe attention block, and gates the result using unsupervised market-regime detection (HMM), so momentum signals are automatically suppressed during ranging/choppy conditions.

---

## 🗂️ Pipeline Overview

The notebook (`btc-cpro-1-01.ipynb`) runs top to bottom as 20 sequential sections:

| # | Section | Purpose |
|---|---------|---------|
| 0 | Imports & Config | Environment setup, GPU detection, centralized `Config` dataclass |
| 1 | Data Loading & Quality Check | Loads 1-minute BTC/USD OHLCV history, resamples to 5m/15m/1h |
| 2 | Dollar Volume Indicators | DV, DV Z-score, buy/sell dollar imbalance (DSDI), avg. transaction value (ATV) |
| 3 | Moving Averages + VWAP | EMA 9/21/50/100/200 and session VWAP, expressed as stationary distances |
| 4 | Timeframe-Specific Momentum Indicators | RSI and related oscillators per timeframe |
| 5 | Cross-Timeframe Indicators | Features that compare state across timeframes |
| 6 | Feature Normalization | Rolling normalization to keep features stationary |
| 7 | Dynamic Candle Builder | Synthetic candle features summarizing higher timeframes |
| 8 | HMM Regime Labeler | 4-state Gaussian HMM trained on smoothed return/volatility features to produce soft regime posteriors |
| 9 | CUSUM Filter + Triple Barrier Labeler | Detects significant market events, then labels each as Bull/Skip/Bear based on which price barrier is hit first |
| 10 | Train/Val/Test Split | Time-ordered split with purging and a 200-bar embargo to prevent leakage |
| 11 | PyTorch Dataset + DataLoader | Multi-timeframe batch construction |
| 12 | Model Components | RevIN normalization, RoPE attention, Transformer blocks, patch encoder, cross-TF attention, regime gate, output heads |
| 13 | Full MSMT Model Assembly | Wires all components into the final multi-task network |
| 14 | Loss Functions | Asymmetric Focal Loss (direction), Huber Loss (strength), KL-Divergence (regime auxiliary task) |
| 15 | Lion Optimizer + Pre-training | Self-supervised masked patch modeling before supervised fine-tuning |
| 16 | Fine-Tuning Loop | Progressive multi-task training schedule |
| 17 | Evaluation Metrics | MCC, accuracy, directional accuracy, high-confidence subset metrics, per-class report |
| 18 | Temperature Scaling | Post-hoc probability calibration on the validation set |
| 19 | Backtest Simulation | Confidence/strength-filtered long-short backtest with fees, Sharpe, drawdown, Calmar ratio |
| 20 | Results Visualisation | Training curves, confusion matrices, equity curves |

---

## 🧠 Model Architecture: MSMT

**MSMT (Multi-Scale Momentum Transformer)** processes each timeframe independently, then fuses them:

1. **RevIN** (Reversible Instance Normalization) — per-sample, per-feature normalization applied before encoding, with learnable affine rescaling
2. **Patch Encoder** (one per timeframe) — groups consecutive bars into patches, projects them, prepends a learned CLS token, and passes them through Transformer blocks using **RoPE** (Rotary Position Embeddings) instead of fixed positional encodings
3. **Cross-Timeframe Attention** — the 1-minute representation queries all four timeframe representations, with an additive bias injected from dynamic candle features on the 5m/15m/1h timeframes
4. **Regime Gate** — a learned, sigmoid-gated modulation that suppresses the momentum signal when the HMM regime posteriors indicate a ranging/low-trend market
5. **Output Heads** — three heads produce: a 3-class direction logit (Bear/Skip/Bull), a continuous [0,1] strength score, and an auxiliary regime prediction used only during training

Config highlights: `D_MODEL=256`, `N_HEADS=4`, `N_LAYERS=2`, `PATCH_SIZE=4`, sequence lengths of 60/12/8/6 bars across the four timeframes.

---

## 🏋️ Training

- **Optimizer:** Lion
- **Pre-training:** self-supervised masked patch modeling (masking ratio 0.20) to learn general market representations before any labels are used
- **Fine-tuning:** progressive multi-task weighting — direction loss dominates early, with strength and regime auxiliary losses phased in over later epochs
- **Losses:** Asymmetric Focal Loss with label smoothing (direction), Huber Loss (strength), KL-Divergence (regime auxiliary)
- **Label leakage control:** purged, embargoed time-based train/val/test split

---

## 📊 Evaluation & Backtesting

- **Classification metrics:** Matthews Correlation Coefficient (MCC), accuracy, directional accuracy (Bull/Bear only), and separate high-confidence-subset metrics (prediction confidence > 0.65)
- **Calibration:** single-parameter temperature scaling fit via LBFGS on validation logits
- **Backtest:** a simple long/short simulation that only trades when both model confidence and strength exceed set thresholds, applies round-trip trading fees, and reports hit rate, total return, annualized Sharpe ratio, max drawdown, and Calmar ratio

---

## 🛠️ Requirements & Environment

Built to run on **Kaggle's free-tier notebook environment** (dual NVIDIA T4 GPUs), using packages available by default:

- Python, PyTorch, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn
- `hmmlearn` (auto-installed at runtime if missing — the only non-default package)

### Data

Expects the [Bitcoin Historical Data (1-min)](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data) dataset from Kaggle, mounted at:

```
/kaggle/input/datasets/mczielinski/bitcoin-historical-data/btcusd_1-min_data.csv
```

If the path doesn't match your environment, update `Config.DATA_PATH` — the notebook will auto-scan `/kaggle/input` and print available CSVs if the configured path isn't found.

### Running

Open the notebook on Kaggle (or any environment with GPU access) and run all cells top to bottom — each section depends on the DataFrames and objects built in the ones before it.

---

## ⚠️ Disclaimer

This project is a research/educational proof-of-concept for momentum classification on historical crypto data. It is **not** a production trading system, has not been forward-tested on live markets, and past backtest performance does not guarantee future results. Do not deploy live capital based on this notebook alone.
