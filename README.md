# European Housing Price Forecasting

A Python coursework project that compares ARIMA, XGBoost and an LSTM on a quarterly house-price index. It forecasts one series at a time and includes a last-observation baseline. It is an experiment in time-series evaluation, not a tool for pricing individual properties.

## Quick start

Use Python 3.11. The baseline and the built-in synthetic series do not need third-party packages.

```bash
python forecast.py
python -m unittest -v
```

For the optional models and PNG plot, activate a virtual environment and install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python forecast.py --models arima xgboost lstm --plot --output outputs/demo
```

To use your own CSV:

```bash
python forecast.py --csv data/housing_prices.csv --country France --horizon 4 --models arima xgboost lstm --plot --output outputs/france
```

The required CSV columns are `country,year,quarter_num,price_index`; extra columns are ignored. Quarters run from 1 to 4, and the index must be positive and finite. Duplicate quarter keys and gaps within a country's usable series are rejected. The original course dataset is not redistributed because its source and redistribution terms have not been independently confirmed. The built-in demonstration is synthetic, not evidence about the European housing market.

## Example output

![Fixed-origin baseline forecast on synthetic observations](synthetic-example.png)

Generated with `python forecast.py --plot --output outputs/demo`. The dotted line marks the forecast origin; the dashed line is the last-observation baseline.

## Evaluation

- The latest five observed quarters are the default holdout, selected before fitting. Every model predicts the same dates; the test observations are not supplied as lags.
- ARIMA uses order (1, 1, 0). XGBoost uses lagged price levels; the LSTM receives the same recent price window in chronological order and scales it with training data only.
- XGBoost and LSTM predict recursively from a fixed origin: each prediction becomes an input for the next quarter. The last-observation baseline stays constant across the horizon.
- The script saves `predictions.csv` (quarter, actual and model forecasts) and `metrics.csv` (RMSE and MAE, in index points). Use `--plot` for `forecast.png`.
- The code requires at least eight training quarters (and at least four training windows). For a 12-quarter series, use a holdout of at most four quarters with the default lags. One chronological holdout is useful for a classroom comparison, but insufficient to rank models reliably. Short histories favor simple baselines; recursive errors can accumulate and model choices are not tuned on the holdout.

