# Leakage-free benchmarking of stock-selection models on Chinese A-shares

Code accompanying the manuscript *"Leakage-Free Benchmarking of Deep Learning Stock-Selection Models on Chinese A-Shares: An Audit of Open-Source Pipelines and of Fundamental and News Signals"* (submitted to PeerJ Computer Science).

The repository contains (i) fixes for four leakage/bias issues found in a Qlib-based pipeline, (ii) the unified evaluation protocol for 22 models on CSI300, CSI500 and CSI1000, (iii) the construction of 13 fundamental/money-flow factors and 24 news features, and (iv) the backtest, diagnostic and figure scripts used in the paper.

## Environment

Ubuntu (WSL2), Python 3.11, Qlib 0.9.6.99, PyTorch 2.7 (CUDA 12.8), NumPy 2.4, pandas 2.3. See Table 5 of the paper for hardware.

```bash
pip install -r requirements.txt
```

## Data

* **Price–volume data**: Qlib `cn_data` bundle (`~/.qlib/qlib_data/cn_data`), updated to 2025-12-31 with Qlib's public data scripts.
* **Fundamental, money-flow and news data**: obtained from [Tushare](https://tushare.pro) under licence. **Raw Tushare data are not redistributed.** The scripts in `data_pipeline/` download and process them; set your own tokens via environment variables `TS_FACTOR_TOKEN` and `TS_NEWS_TOKEN` (optionally `TS_HTTP_URL` for a custom API endpoint).

## Protocol

* Label: `Ref($close, -6) / Ref($close, -1) - 1` (5-day forward return).
* Splits: train 2010-01-01–2021-12-10, valid 2022-01-01–2023-12-10, test 2024-01-01–2025-12-25.
* All data handlers start in **2005-01-01** to avoid universe truncation (issue L1).

## Leakage fixes

| Issue | File | Fix |
|---|---|---|
| L1 universe truncation | all runners (`start_time="2005-01-01"`), `count_universe.py` | load from 2005, slice afterwards |
| L2 GATs daily batch sampler | `gats_fixed.py` | batches grouped strictly by trading day |
| L3 label exposure in TS-forecasting models | `examples/benchmarks_fixed/` | encoder window ends at day t; past labels removed from decoder; label channel masked |
| L4 validation optimism | `shuffle_test.py` | within-day shuffled labels, fixed boosting rounds |

## Reproduction order

```bash
# 1. data (requires Tushare tokens)
python data_pipeline/download_factors.py
python data_pipeline/news_dl.py
python data_pipeline/build_names.py
python data_pipeline/news_match_all.py
python data_pipeline/sentiment_all.py
python data_pipeline/news_features.py
python data_pipeline/ts_factor_features.py
python factor_plugin.py                 # builds data/features/plugin_extra.pkl

# 2. test-period predictions
bash queue_final_A.sh                   # qlib-native models x {base, fac, news, fac_news}
bash queue_final_B.sh                   # TRA, MASTER, KANGRU, RegimeRankFormer, TS-forecasting models

# 3. backtests
bash run_bt_all.sh                      # bt.py run/ens/summary

# 4. diagnostics and audits
python count_universe.py
python diag_p1.py                       # full universe
python diag_p1.py --trunc               # truncated universe (L1 comparison)
python shuffle_test.py
MARKETS=csi300 python run_baselines_valid.py GATs,GATs_fixed

# 5. tables and figures
python analysis/an.py; python analysis/an2.py; python analysis/mktex2.py
python analysis/figs.py; python analysis/figs2.py; python analysis/figs3.py
```

## Citation

See `CITATION.cff`. Please cite the archived version (Zenodo DOI) together with the paper.

## Licence

MIT (code). Third-party data remain subject to their providers' terms.
