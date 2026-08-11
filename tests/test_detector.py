import unittest

import pandas as pd

from anomaly_detector import detect_anomalies, summarize_results


class DetectorTest(unittest.TestCase):
    def test_detects_normal_warning_and_anomaly_rows(self):
        data = pd.DataFrame({"temperature": [50, 52, 56, 70]})
        configs = {
            "temperature": {
                "critical_low": 40,
                "warning_low": 45,
                "warning_high": 55,
                "critical_high": 60,
                "rate_limit": 0,
            }
        }

        result = detect_anomalies(data, configs, rolling_window=3, z_threshold=99)

        self.assertEqual(result["판정"].tolist(), ["정상", "정상", "주의", "이상"])
        self.assertEqual(summarize_results(result)["건수"].tolist(), [2, 1, 1])

    def test_missing_value_is_warning(self):
        data = pd.DataFrame({"pressure": [4.1, None, 4.2]})
        configs = {
            "pressure": {
                "critical_low": 3.0,
                "warning_low": 3.5,
                "warning_high": 4.8,
                "critical_high": 5.2,
                "rate_limit": 0,
            }
        }

        result = detect_anomalies(data, configs)
        self.assertEqual(result.loc[1, "판정"], "주의")
        self.assertIn("결측값", result.loc[1, "판정_원인"])


if __name__ == "__main__":
    unittest.main()
