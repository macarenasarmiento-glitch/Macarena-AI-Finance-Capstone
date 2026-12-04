# Forward-looking risk targeting: ML volatility forecasts vs the volatility-control rule

AI for Finance, MiF AG-1 (IE University) - Final Capstone, Type A. Author: Macarena Sarmiento.

**Question.** Can HAR, GARCH, ridge, gradient boosting and LSTM volatility forecasts manage the risk of a four-asset risk-parity portfolio (SPY, TLT, GLD, EEM) better than the trailing realized-volatility rule used by volatility-control funds, net of transaction costs?

## Run it
- **Colab / Jupyter:** open `Capstone_Volatility_RiskParity.ipynb` and run all cells. About 7 minutes on a CPU (the LSTM is almost all of it). Set `RUN_LSTM = False` for a ~2 minute run without the LSTM.
- **Local:** `pip install -r requirements.txt`, then `jupyter nbconvert --to notebook --execute Capstone_Volatility_RiskParity.ipynb`.
- The notebook writes every table to `results/` and every figure to `figures/`. These are the files cited in the manuscript.

## Data
Yahoo Finance via `yfinance`: SPY, TLT, GLD, EEM, ^VIX, ^IRX (daily OHLC, adjusted close, to 4 Dec 2026). A frozen snapshot is in `data/` and is used by default so results reproduce exactly. If `data/` is missing the notebook downloads fresh data (Yahoo revises adjusted prices, so numbers may differ slightly).

## Structure
- `Capstone_Volatility_RiskParity.ipynb` - the full pipeline (executed, with outputs)
- `src_pipeline_script.py` - the same code as a plain script
- `data/`, `results/`, `figures/`

## Reproducibility notes
Seeds are fixed. A clean run without cache reproduced all result tables identically (max absolute difference 0.0 against the development run). Dependencies: see `requirements.txt` (developed with Python 3.13, TensorFlow 2.22, arch 9.0, pandas 3.0).

## Generative AI
Claude (Anthropic) was used to help draft and debug code and text. The author reviewed and takes responsibility for all content.
