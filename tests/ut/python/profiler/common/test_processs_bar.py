# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Unit tests for ProcessBar."""
import unittest
from unittest.mock import patch
import time
from mindspore.profiler.common.process_bar import ProcessBar


class TestProcessBar(unittest.TestCase):
    """Test ProcessBar class."""

    def setUp(self):
        """Set up the test environment."""
        self.test_data = range(5)
        self.desc = "Testing"

    @patch('sys.stdout.write')
    def test_process_bar_should_iteration_correctly_when_valid_iterator(self, mock_write):
        """Test ProcessBar should iteration correctly when valid iterator."""
        process_bar = ProcessBar(self.test_data, desc=self.desc)

        items = list(process_bar)
        self.assertEqual(items, list(self.test_data))
        self.assertEqual(process_bar.current, len(self.test_data))

        mock_write.assert_called()
        mock_write.assert_called_with('\n')

    def test_process_bar_should_raise_value_error_when_invalid_iterator(self):
        """Test ProcessBar should raise ValueError when invalid iterator."""
        with self.assertRaises(ValueError):
            for _ in ProcessBar():
                pass

    @patch('sys.stdout.write')
    def test_process_bar_should_print_progress_correctly_when_valid_iterator(self, mock_write):
        """Test ProcessBar should print progress correctly when valid iterator."""
        process_bar = ProcessBar(self.test_data, desc=self.desc, update_interval=0.001)

        for _ in process_bar:
            time.sleep(0.01)

        self.assertEqual(mock_write.call_count, len(self.test_data) + 1) # +1 for the final newline
        mock_write.assert_called_with('\n')

    def test_process_bar_should_raise_value_error_when_invalid_init_params(self):
        """Test ProcessBar should raise ValueError when invalid initialization parameters."""
        # Test iterable parameter
        invalid_iterables = [
            (123, "Must provide an iterable"),
            (None, "Must provide an iterable"),
            (1.23, "Must provide an iterable"),
        ]
        for invalid_iter, expected_msg in invalid_iterables:
            with self.assertRaisesRegex(ValueError, expected_msg):
                ProcessBar(iterable=invalid_iter)

        # Test desc parameter
        invalid_descs = [
            (123, "desc must be a string"),
            (1.23, "desc must be a string"),
            ([], "desc must be a string"),
            ({}, "desc must be a string"),
        ]
        for invalid_desc, expected_msg in invalid_descs:
            with self.assertRaisesRegex(ValueError, expected_msg):
                ProcessBar(self.test_data, desc=invalid_desc)

        # Test bar_length parameter
        invalid_lengths = [
            ("20", "bar_length must be an integer"),
            (1.5, "bar_length must be an integer"),
            (0, "bar_length must be greater than 0"),
            (-1, "bar_length must be greater than 0"),
            ([], "bar_length must be an integer"),
        ]
        for invalid_len, expected_msg in invalid_lengths:
            with self.assertRaisesRegex(ValueError, expected_msg):
                ProcessBar(self.test_data, bar_length=invalid_len)

        # Test update_interval parameter
        invalid_intervals = [
            ("0.1", "update_interval must be a float"),
            ([], "update_interval must be a float"),
            ({}, "update_interval must be a float"),
            (-0.1, "update_interval must be greater than 0"),
            (-1, "update_interval must be a float"),
        ]
        for invalid_interval, expected_msg in invalid_intervals:
            with self.assertRaisesRegex(ValueError, expected_msg):
                ProcessBar(self.test_data, update_interval=invalid_interval)