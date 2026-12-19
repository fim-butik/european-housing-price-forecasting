"""Fixed-origin backtesting for a single quarterly house-price index."""
import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import statistics


@dataclass(frozen=True)
class Observation:
    quarter: int
    price: float


def label(quarter):
    year, slot = divmod(quarter, 4)
    return f"{year}-Q{slot + 1}"


def load_series(path, country):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"country", "year", "quarter_num", "price_index"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV needs columns: {', '.join(sorted(required))}")
        observations = []
        seen = set()
        for row in reader:
            if row["country"].strip().casefold() != country.casefold():
                continue
            year, slot = int(row["year"]), int(row["quarter_num"])
            if not 1 <= slot <= 4 or year < 1:
                raise ValueError(f"Invalid quarter at row {reader.line_num}")
            quarter = year * 4 + slot - 1
            if quarter in seen:
                raise ValueError(f"Duplicate quarter: {label(quarter)}")
            seen.add(quarter)
            if (row["price_index"] or "").strip():
                price = float(row["price_index"])
                if not math.isfinite(price) or price <= 0:
                    raise ValueError(f"Invalid price index at row {reader.line_num}")
                observations.append(Observation(quarter, price))
        return check_series(observations)


def check_series(observations):
    observations = sorted(observations, key=lambda row: row.quarter)
    if not observations:
        raise ValueError("No price observations for the selected country")
    for previous, current in zip(observations, observations[1:]):
        if current.quarter != previous.quarter + 1:
            raise ValueError(f"Missing quarter between {label(previous.quarter)} and {label(current.quarter)}")
    return observations


def demo_series():
    # Entirely synthetic, not a series for any actual country.
    return [
        Observation(2000 * 4 + i, round(100 + 0.62 * i + (0, 1.1, -0.5, 1.7)[i % 4] + 2.2 * math.sin(i / 6), 4))
        for i in range(80)
    ]


def lag_features(history, lags):
    return [history[-offset] for offset in range(1, lags + 1)]


def recursive_forecast(train, lags, horizon, predict):
    history = list(train)
    output = []
    for _ in range(horizon):
        price = float(predict(lag_features(history, lags)))
        if not math.isfinite(price):
            raise ValueError("The model returned a non-finite forecast")
        history.append(price)
        output.append(price)
    return output


def evaluate(series, horizon, lags, models, epochs, seed):
    if horizon < 1 or lags < 1 or epochs < 1:
        raise ValueError("horizon, lags and epochs must be positive")
    if len(series) - horizon < max(lags + 4, 8):
        raise ValueError("Not enough training quarters; reduce the horizon and use a longer series")
    train, test = series[:-horizon], series[-horizon:]
    history = [row.price for row in train]
    forecasts = {"last_observation": [history[-1]] * horizon}
    features = [lag_features(history[:i], lags) for i in range(lags, len(history))]
    target = history[lags:]
    if "arima" in models:
        from statsmodels.tsa.arima.model import ARIMA

        model = ARIMA(history, order=(1, 1, 0)).fit()
        forecasts["arima"] = [float(x) for x in model.forecast(horizon)]
    if "xgboost" in models:
        from xgboost import XGBRegressor

        model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=seed, n_jobs=1)
        model.fit(features, target)
        forecasts["xgboost"] = recursive_forecast(history, lags, horizon, lambda row: model.predict([row])[0])
    if "lstm" in models:
        import numpy as np
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        low, high = min(history), max(history)
        scale = high - low or 1.0

        def to_scaled(windows):
            x = np.asarray(windows, dtype="float32")
            return ((x - low) / scale)[..., None]

        model = tf.keras.Sequential([
            tf.keras.Input(shape=(lags, 1)),
            tf.keras.layers.LSTM(24),
            tf.keras.layers.Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(to_scaled([window[::-1] for window in features]),
                  ((np.asarray(target, dtype="float32") - low) / scale)[:, None],
                  epochs=epochs, shuffle=False, verbose=0)
        forecasts["lstm"] = recursive_forecast(
            history, lags, horizon,
            lambda row: float(model(to_scaled([row[::-1]]), training=False).numpy()[0, 0]) * scale + low,
        )
    for name, predicted in forecasts.items():
        if len(predicted) != len(test) or not all(math.isfinite(x) for x in predicted):
            raise ValueError(f"Invalid forecast from {name}")
    return train, test, forecasts


def metrics(actual, forecast):
    if len(actual) != len(forecast) or not actual:
        raise ValueError("Forecast and observations must cover the same quarters")
    errors = [prediction - truth for truth, prediction in zip(actual, forecast)]
    return math.sqrt(statistics.fmean(e * e for e in errors)), statistics.fmean(abs(e) for e in errors)


def write_results(dest, train, test, forecasts, title, plot=False):
    dest.mkdir(parents=True, exist_ok=True)
    truth = [row.price for row in test]
    with (dest / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "rmse", "mae"])
        for name, values in forecasts.items():
            rmse, mae = metrics(truth, values)
            writer.writerow([name, f"{rmse:.6f}", f"{mae:.6f}"])
            print(f"{name:16s} RMSE {rmse:8.3f}  MAE {mae:8.3f}")
    with (dest / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["quarter", "actual", *forecasts])
        for i, row in enumerate(test):
            writer.writerow([label(row.quarter), row.price, *(values[i] for values in forecasts.values())])
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        anchor = train[-1]
        ax.plot([row.quarter for row in train], [row.price for row in train], label="Training observations")
        ax.plot([row.quarter for row in [anchor, *test]], [row.price for row in [anchor, *test]], label="Holdout observations")
        for model, values in forecasts.items():
            ax.plot([anchor.quarter, *(row.quarter for row in test)], [anchor.price, *values], "--", label=model)
        years = list(range(train[0].quarter // 4 * 4, test[-1].quarter + 1, 8))
        ax.set_xticks(years, [str(year // 4) for year in years], rotation=30)
        ax.axvline(anchor.quarter + 0.5, color="grey", linestyle=":", linewidth=1)
        ax.set(xlabel="Year", ylabel="Price index", title=title)
        ax.legend()
        fig.savefig(dest / "forecast.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Local CSV; omit for synthetic demonstration data")
    parser.add_argument("--country", default="France", help="Country to select when using a CSV")
    parser.add_argument("--models", nargs="+", choices=("arima", "xgboost", "lstm"), default=[])
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--lags", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    title = f"{args.country} housing price index" if args.csv else "Synthetic series (not housing market data)"
    try:
        series = load_series(args.csv, args.country) if args.csv else demo_series()
        train, test, forecasts = evaluate(series, args.horizon, args.lags, args.models, args.epochs, args.seed)
        print(f"{title} | holdout: {label(test[0].quarter)} to {label(test[-1].quarter)}")
        write_results(args.output, train, test, forecasts, title, args.plot)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()

