import unittest
from unittest.mock import patch
from decimal import Decimal

from mindspore.profiler.analysis.time_convertor import TimeConvertor


class TestTimeConvertor(unittest.TestCase):

    @patch.object(TimeConvertor, "_read_host_start_log")
    @patch.object(TimeConvertor, "_read_start_info")
    @patch.object(TimeConvertor, "_get_freq_from_msprof")
    def setUp(self, mock_get_freq, mock_read_start_info, mock_read_host_start_log):
        TimeConvertor._clock_monotonic_raw = 1000000000
        TimeConvertor._cntvct = 2000000000
        TimeConvertor._collectionTimeBegin = 3000000000
        TimeConvertor._clockMonotonicRaw = 4000000000
        TimeConvertor._freq = 100.0

        TimeConvertor._localtime_diff = TimeConvertor._clock_monotonic_raw + (
            TimeConvertor._collectionTimeBegin * TimeConvertor.US_TO_NS
            - TimeConvertor._clockMonotonicRaw
        )

        TimeConvertor.set_paths(
            "/mock/msprof/profile/path", "/mock/msprof/profile/host/path"
        )
        TimeConvertor._is_loaded = True

    def test_convert_syscnt_to_timestamp_us_should_calculate_correctly_when_syscnt_is_valid(self):
        result = TimeConvertor.convert_syscnt_to_timestamp_us(30000000000)
        self.assertIsInstance(result, Decimal)
        self.assertEqual(result, Decimal("3277000000.000"))

        result = TimeConvertor.convert_syscnt_to_timestamp_us(20000000000)
        self.assertEqual(result, Decimal("3177000000.000"))

    def tearDown(self):
        TimeConvertor._is_loaded = False


if __name__ == "__main__":
    unittest.main()
