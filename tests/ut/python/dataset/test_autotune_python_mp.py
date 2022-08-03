# Copyright 2022 Huawei Technologies Co., Ltd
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
"""
Testing Dataset Autotune supporting enabling or disabling Python Multiprocessing
"""
import platform
from unittest.mock import patch, MagicMock
import numpy as np
import pytest

from mindspore import log as logger
from mindspore.dataset import transforms
import mindspore.dataset as ds

# pylint: disable=unused-variable


def my_slow_func(x):
    for i in range(10000):
        x += (1.234 + float(i)) if i % 2 else (-1.234 - float(i))
    return x


def my_fast_func(x):
    for i in range(10):
        x += 1 if i % 2 else -1
    return x


def my_fast_batch_func(col_list, batch_info):
    return ([arr for arr in col_list],)


def create_dataset(ds_size: int, row_size: int):
    np.random.seed(1)
    np_data = np.random.random((ds_size, row_size))
    return ds.NumpySlicesDataset(np_data, shuffle=False)


def has_py_transform(ts):
    return not all('_c_dataengine' in str(x.__class__) for x in ts)


@pytest.mark.forked
class TestAutotunePythonMp:
    # Note: Use pytest fixture tmp_path to create files within this temporary directory,
    # which is automatically created for each test and deleted at the end of the test.

    @staticmethod
    def run_complex_test(operations, mp_state: bool, num_workers: int):
        data = create_dataset(1000, 2)
        data = data.map(operations=operations,
                        num_parallel_workers=num_workers,
                        python_multiprocessing=mp_state,
                        )
        itr = data.create_dict_iterator(num_epochs=1, output_numpy=True)
        for _ in enumerate(itr):
            pass

    @staticmethod
    def run_map_test(operations, mp_state: bool, num_workers: int, expected_decision: bool, capfd):
        data = create_dataset(1000, 2)
        data = data.map(operations=operations,
                        num_parallel_workers=num_workers,
                        python_multiprocessing=mp_state,
                        )
        itr = data.create_dict_iterator(num_epochs=1, output_numpy=True)
        map_operation = None
        for idx, _ in enumerate(itr):
            if not map_operation:
                map_operation = itr.dataset
            if idx == 0 and platform.system().lower() != 'windows': # verify the initial mp_state
                if has_py_transform(map_operation.operations):
                    assert map_operation.process_pool.is_mp_enabled() == mp_state
        if has_py_transform(map_operation.operations): # skip if no python transform
            if platform.system().lower() == 'windows':
                _, err = capfd.readouterr()
                assert "Python multiprocessing is not supported on Windows platform." in err
                assert map_operation.process_pool is None
            else: # verify the final Python multiprocessing state
                assert map_operation.process_pool.is_mp_enabled() == expected_decision

    @staticmethod
    def run_batch_test(operation, mp_state: bool, num_workers: int, expected_decision: bool, capfd):
        data = create_dataset(20000, 2)
        data = data.batch(batch_size=2,
                          per_batch_map=operation,
                          num_parallel_workers=num_workers,
                          python_multiprocessing=mp_state)
        itr = data.create_dict_iterator(num_epochs=1, output_numpy=True)
        batch_operation = None
        for idx, _ in enumerate(itr):
            if not batch_operation:
                batch_operation = itr.dataset
            if idx == 0 and platform.system().lower() != 'windows': # verify the initial mp_state
                assert batch_operation.process_pool.is_mp_enabled() == mp_state
        # verify the final Python multiprocessing state
        if platform.system().lower() == 'windows':
            _, err = capfd.readouterr()
            assert "Python multiprocessing is not supported on Windows platform." in err
            assert batch_operation.process_pool is None
        else:
            assert batch_operation.process_pool.is_mp_enabled() == expected_decision


    @staticmethod
    @pytest.mark.parametrize("num_workers", (2, 16))
    @pytest.mark.parametrize("mp_state", (False, True))
    def test_map_slow_py_op(num_workers, mp_state, capfd):
        """
        Feature: Autotuning
        Description: Test autotuning the Python multiprocessing for a slow Map op
        Expectation: Pipeline runs successfully and AT determines Python MP should be enabled
        """
        logger.info("test_map_slow_py_op, num_workers: {}, initial MP state: {}".format(num_workers, mp_state))
        operations = [my_slow_func]
        expected_decision = True
        TestAutotunePythonMp.run_map_test(operations, mp_state, num_workers, expected_decision, capfd)

    @staticmethod
    @pytest.mark.parametrize("num_workers", (2, 16))
    @pytest.mark.parametrize("mp_state", (False, True))
    def test_map_fast_py_op(num_workers, mp_state, capfd):
        """
        Feature: Autotuning
        Description: Test autotuning the Python multiprocessing for a fast Map op
        Expectation: Pipeline runs successfully and AT determines Python MP should be disabled
        """
        logger.info("test_map_fast_py_op, num_workers: {}, initial MP state: {}".format(num_workers, mp_state))
        operations = [my_fast_func]
        expected_decision = False
        TestAutotunePythonMp.run_map_test(operations, mp_state, num_workers, expected_decision, capfd)

    @staticmethod
    @pytest.mark.parametrize("num_workers", (2, 16))
    @pytest.mark.parametrize("mp_state", (False, True))
    def test_map_c_op(num_workers, mp_state, capfd):
        """
        Feature: Autotuning
        Description: Test autotuning the Python multiprocessing for a Map op with no python transformation
        Expectation: Pipeline runs successfully and Python MP phase is skipped
        """
        logger.info("test_map_c_op, num_workers: {}, initial MP state: {}".format(num_workers, mp_state))
        c_op = transforms.TypeCast(int)
        operations = [c_op]
        expected_decision = False
        TestAutotunePythonMp.run_map_test(operations, mp_state, num_workers, expected_decision, capfd)

    @staticmethod
    @pytest.mark.parametrize("num_workers", (2, 16))
    @pytest.mark.parametrize("mp_state", (False, True))
    def test_batch_fast_py_op(num_workers, mp_state, capfd):
        """
        Feature: Autotuning
        Description: Test autotuning the Python multiprocessing for a Batch op
        Expectation: Pipeline runs successfully and AT determines Python MP should be disabled
        """
        logger.info("test_batch_fast_py_op, num_workers: {}, initial MP state: {}".format(num_workers, mp_state))
        operation = my_fast_batch_func
        expected_decision = False
        TestAutotunePythonMp.run_batch_test(operation, mp_state, num_workers, expected_decision, capfd)

    @staticmethod
    @pytest.mark.parametrize("num_workers", (2, 16))
    @pytest.mark.parametrize("mp_state", (False, True))
    def test_multiple_map_py_ops(num_workers, mp_state):
        """
        Feature: Autotuning
        Description: Test autotuning the Python multiprocessing for with a Map opwith multiple pyfuncs
        Expectation: Pipeline runs successfully
        """
        logger.info("test_map_fast_py_op, num_workers: {}, initial MP state: {}".format(num_workers, mp_state))
        operations = [my_fast_func, my_fast_func]
        TestAutotunePythonMp.run_complex_test(operations, mp_state, num_workers)

    @staticmethod
    @pytest.mark.parametrize("num_workers", (2, 16))
    @pytest.mark.parametrize("mp_state", (False, True))
    @patch('platform.system')
    def test_map_windows(patched, num_workers, mp_state, capfd):
        """
        Feature: Autotuning
        Description: Test autotuning the Python multiprocessing for a Map op on (mocked) Windows platform
        Expectation: Pipeline runs successfully without creating an MP pool and produces a warning
        """
        platform.system = MagicMock(return_value="Windows")
        logger.info("test_map_windows, num_workers: {}, initial MP state: {}".format(num_workers, mp_state))
        operation = my_fast_func
        expected_decision = False
        TestAutotunePythonMp.run_map_test(operation, mp_state, num_workers, expected_decision, capfd)

    @staticmethod
    @pytest.mark.parametrize("num_workers", (2, 16))
    @pytest.mark.parametrize("mp_state", (False, True))
    @patch('platform.system')
    def test_batch_windows(patched, num_workers, mp_state, capfd):
        """
        Feature: Autotuning
        Description: Test autotuning the Python multiprocessing for a Batch op on (mocked) Windows platform
        Expectation: Pipeline runs successfully without creating an MP pool and produces a warning
        """
        platform.system = MagicMock(return_value="Windows")
        logger.info("test_batch_windows, num_workers: {}, initial MP state: {}".format(num_workers, mp_state))
        operation = my_fast_batch_func
        expected_decision = False
        TestAutotunePythonMp.run_batch_test(operation, mp_state, num_workers, expected_decision, capfd)

    @pytest.fixture(autouse=True)
    def setup_method(self, tmp_path):
        self.monitor_sampling_interval_original = ds.config.get_monitor_sampling_interval()
        ds.config.set_monitor_sampling_interval(10)
        self.autotune_interval_original = ds.config.get_autotune_interval()
        ds.config.set_autotune_interval(10)
        ds.config.set_enable_autotune(True, str(tmp_path / "file.json"))
        self.mem_original = ds.config.get_enable_shared_mem()
        ds.config.set_enable_shared_mem(False)

    def teardown_method(self):
        ds.config.set_enable_autotune(False)
        ds.config.set_monitor_sampling_interval(self.monitor_sampling_interval_original)
        ds.config.set_autotune_interval(self.autotune_interval_original)
        ds.config.set_enable_shared_mem(self.mem_original)
