# Time Series Anomaly Detection

A demonstration project for time series anomaly detection using statistical methods and autoregressive models.

![Anomaly detection example](time_series/detection.png)

## Overview

The Jupyter notebook demonstrates a complete anomaly detection pipeline: loading and preprocessing time series, restoring regular sampling intervals, applying transformations, detecting anomalies, and visualizing the results. Matplotlib and Plotly helpers provide static and interactive plots.

The [technical report](tech_report/tech_report.pdf) describes the methods, benchmark results, and integration into a production monitoring system. Its [LaTeX source](tech_report/tech_report.tex) is included. The notebook demonstrates the detection pipeline; the production library and service described in the report are not included in this repository.

The original Russian version is preserved in the [`russian_version`](https://github.com/wwwwwert/Anomaly-Detection-Demo/tree/russian_version) branch.

## Installation and usage

Python 3.10 or later is required. Run the following commands from the repository root.

### Option 1: pip

```bash
# Create a virtual environment
python -m venv .venv

# Activate it (Linux/macOS)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the notebook
jupyter notebook anomaly_detection.ipynb
```

### Option 2: uv (recommended)

With [uv](https://docs.astral.sh/uv/) installed:

```bash
# Install dependencies and create the environment
uv sync

# Start the notebook
uv run jupyter notebook anomaly_detection.ipynb
```

## Building the technical report

With TeX Live installed (including `latexmk` and `biber`):

```bash
cd tech_report
latexmk -pdf -interaction=nonstopmode -halt-on-error tech_report.tex
```

The output is `tech_report/tech_report.pdf`. To remove auxiliary files while keeping the PDF, run `latexmk -c` in the same directory.

## Algorithm comparison

The table summarizes the deployment assumptions and capabilities discussed in the report; it is not a benchmark of every implementation or model version.

| Algorithm | Confidence interval | Forecasting | Seasonality | Outlier robustness | Stateless | Zero-shot | CPU-only | Small footprint | User parameters |
|---|---|---|---|---|---|---|---|---|---|
| Stable Autoregression | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | 1–2 |
| Autoregression | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ | ✅ | ✅ | 1–2 |
| Seasonal Decomposition | ✅ | ⚠️ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 1–2 |
| [Spectral Residual](https://arxiv.org/abs/1906.03821) (Microsoft) | ❌ | ❌ | ⚠️ | ✅ | ✅ | ✅ | ✅ | ✅ | 1 |
| [S-H-ESD](https://arxiv.org/abs/1704.07706) (Twitter) | ❌ | ❌ | ✅ | ✅ | ✅ | ⚠️ | ✅ | ✅ | 3–4 |
| [MEDIFF](https://arxiv.org/abs/2008.09245) (eBay) | ❌ | ❌ | ✅ | ✅ | ✅ | ⚠️ | ✅ | ✅ | 3–4 |
| [Donut](https://arxiv.org/abs/1802.03903) (Alibaba) | ❌ | ❌ | ✅ | ✅ | ❌ | ❌ | ⚠️ | ⚠️ | ~5 |
| [CARLA](https://doi.org/10.1016/j.patcog.2024.110874) (Microsoft) | ❌ | ❌ | ⚠️ | ⚠️ | ❌ | ❌ | ⚠️ | ⚠️ | ~5 |
| [Prophet](https://doi.org/10.1080/00031305.2017.1380080) (Meta) | ✅ | ✅ | ✅ | ⚠️ | ✅ | ⚠️ | ⚠️ | ⚠️ | ~10 |
| [Chronos](https://arxiv.org/abs/2403.07815) (Amazon) | ✅ | ✅ | ⚠️ | ⚠️ | ✅ | ✅ | ❌ | ❌ | 2–3 |
| [TimesFM](https://arxiv.org/abs/2310.10688) (Google) | ✅ | ✅ | ⚠️ | ⚠️ | ✅ | ✅ | ❌ | ❌ | 2–3 |

Legend: ✅ supported · ⚠️ partial support / limitations · ❌ unsupported under the stated deployment assumptions

### Column definitions

- **Confidence interval** — provides bounds for expected values out of the box, rather than only a point forecast, anomaly score, or binary decision. Chronos and TimesFM are marked ✅ because they provide forecast quantiles.
- **Forecasting** — predicts future values, rather than only evaluating the current observation. Seasonal Decomposition is marked ⚠️ because its forecast simply repeats the seasonal profile without modeling the dynamics.
- **Seasonality** — accounts for daily or weekly patterns without manual labeling.
- **Outlier robustness** — anomalies in the input context do not disrupt subsequent detection, through robust estimates such as the median and MAD, or through a hidden state.
- **Stateless** — retains no series-specific state between calls; each computation uses the context supplied in the request. Donut and CARLA require a trained model and saved weights.
- **Zero-shot** — works from the first call using only the request context, without prior fitting to the series. S-H-ESD, Prophet, and MEDIFF require no pretrained model, but need a long history spanning several complete seasons; performance deteriorates on short contexts.
- **CPU-only** — suitable for real-time CPU deployment. Prophet runs without a GPU but is slow (up to approximately 470 seconds per series in the benchmark). GPU inference is assumed for Chronos and TimesFM in the deployment setting considered here.
- **Small footprint** — fits a lightweight stateless worker with few dependencies and modest memory usage. Foundation models have a larger footprint (approximately 8–710 million parameters for Chronos and 200 million for TimesFM in the versions considered).
- **User parameters** — the number of settings an on-call engineer needs to configure, such as a threshold or window size.
