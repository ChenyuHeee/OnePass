"""Check the scale, baseline pairing and sign of the L1 projection error."""
from decimal import Decimal as D
from unittest import TestCase, main

import verify as v


class PredictionTest(TestCase):
    def setUp(self):
        probe = (v.DATA / "raw/probe-dots.txt").read_text()
        self.rows = v.ratios(v.probes(probe))

    def test_registered_values(self):
        forecasts = v.forecasts(self.rows)
        self.assertEqual([r["baseline"] for r in forecasts], ["pair-B", "reverse-B"])
        self.assertEqual([r["predicted_saving_s"] for r in forecasts],
                         [D("334.808224"), D("361.990400")])
        self.assertEqual([r["predicted_body_s"] for r in forecasts],
                         [D("5387.454976"), D("5332.945400")])

    def test_order_matters(self):
        for row in self.rows:
            row["round"] = 3 - row["round"]
        with self.assertRaisesRegex(ValueError, "forecast"):
            v.forecasts(self.rows)

    def test_sign_and_reused_observation(self):
        first, second = v.forecasts(self.rows)
        for delta in (D(-1), D(0), D(1)):
            measured = first["predicted_body_s"] - delta
            x, y = v.compare(self.rows, {"run": "cache-D", "body_s": measured})
            self.assertEqual(x["observed_body_s"], y["observed_body_s"])
            self.assertEqual(x["observed_minus_predicted_s"], delta)
            self.assertEqual(y["observed_minus_predicted_s"], second["predicted_body_s"]-measured)


if __name__ == "__main__":
    main()
