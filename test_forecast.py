from pathlib import Path
import csv
import tempfile
import unittest

from forecast import demo_series, evaluate, load_series, metrics, recursive_forecast, write_results


class ForecastTests(unittest.TestCase):
    def test_metrics_and_bad_input(self):
        self.assertEqual(metrics([1, 4], [3, 6]), (2, 2))
        with self.assertRaises(ValueError):
            metrics([1, 2], [1])

    def test_recursive_predictor_consumes_predictions_not_holdout(self):
        self.assertEqual(recursive_forecast([12, 14], 2, 3, lambda row: 2 * row[0] - row[1]), [16, 18, 20])

    def test_baseline_fixed_origin_and_csv_alignment(self):
        train, test, forecasts = evaluate(demo_series(), 5, 3, [], 1, 42)
        self.assertEqual(forecasts["last_observation"], [train[-1].price] * 5)
        self.assertEqual(test[0].quarter, train[-1].quarter + 1)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            write_results(dest, train, test, forecasts, "synthetic")
            with (dest / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(test))
            self.assertEqual(float(rows[0]["actual"]), test[0].price)

    def test_sorting_and_gap_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            input_path = Path(folder) / "schema.csv"
            header = "country,year,quarter_num,price_index\n"
            input_path.write_text(header + "France,2024,2,110\nFrance,2024,1,100\n", encoding="utf-8")
            self.assertEqual([x.price for x in load_series(input_path, "france")], [100.0, 110.0])
            input_path.write_text(header + "France,2024,1,100\nFrance,2024,3,111\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing quarter"):
                load_series(input_path, "France")
            input_path.write_text(header + "France,2024,1,100\nFrance,2024,1,111\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate quarter"):
                load_series(input_path, "France")


if __name__ == "__main__":
    unittest.main()

