# Copyright 2025 Huawei Technologies Co., Ltd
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
# ==============================================================================

import collections
import multiprocessing
import os
import random
import signal
import subprocess
import time

import numpy as np
import psutil
import pytest

import mindspore as ms
import mindspore.dataset as ds
from mindspore.dataset.dataloader import (
    DataLoader,
    Dataset,
    default_collate,
    default_convert,
    get_worker_info,
    IterableDataset,
)
from mindspore.dataset.dataloader.dataloader import _MultiProcessIterator


def test1():
    assert default_convert(1) == 1
    assert default_convert(np.array([1])) == ms.Tensor([1])


def test2():
    res1 = default_convert([np.array([0, 1]), np.array([2, 3]), 5])
    exp1 = [ms.Tensor([0, 1]), ms.Tensor([2, 3]), 5]

    for t, e in zip(res1, exp1):
        if isinstance(t, ms.Tensor):
            assert (t == e).all()
        else:
            assert t == e


class ImmutableMapping(collections.abc.Mapping):
    def __init__(self, data):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)


class UnsupportedMutableMapping(collections.abc.MutableMapping):
    def __init__(self, data):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        self._data[key] = value

    def __delitem__(self, key):
        del self._data[key]

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    # 故意不实现 copy 方法
    def __copy__(self):
        raise TypeError("不支持 copy 操作")


def test3():
    dataloader1 = default_convert(ImmutableMapping({0: "a", 1: "b"}))
    print(dataloader1)
    dataloader2 = default_convert(UnsupportedMutableMapping({0: "x", 1: "y"}))
    assert dataloader2 == {0: "x", 1: "y"}


def test4():
    inputs = [ms.Tensor(np.array(1, dtype=np.uint8)), ms.Tensor(np.array(False, dtype=np.uint8))]
    # inputs = [ms.Tensor(np.array(1, dtype=np.uint8)), ms.Tensor(np.array(False, dtype=np.float32))]
    print(type(default_collate(inputs)))


class MySampler:
    def __init__(self, num_samples):
        self.num_samples = num_samples
        self.index = 0

    def __iter__(self):
        self.index = 0
        return self

    def __next__(self):
        if self.index < self.num_samples:
            data = self.index
            self.index += 1
            return data
        else:
            raise StopIteration


class MyDataset(ds.Dataset):
    def __init__(self, num_samples):
        super().__init__()
        self.num_samples = num_samples
        self.data = [idx for idx in range(num_samples)]

    def __getitem__(self, index):
        return np.array(self.data[index])

    def __len__(self):
        return self.num_samples


class MyIterDataset(ds.dataloader.dataset.IterableDataset):
    def __init__(self, num_samples):
        super().__init__()
        self.num_samples = num_samples
        self.data = [np.array(idx) for idx in range(num_samples)]

    def __iter__(self):
        return iter(self.data)


def test_dataloader_single_process_iteration_mapdataset():
    dataset = MyDataset(10)
    sampler = MySampler(5)
    dataloader = ds.dataloader.DataLoader(dataset, batch_size=None, sampler=sampler)
    for data in dataloader:
        print(data, type(data))


def test_dataloader_single_process_iteration_iterdataset():
    dataset = MyIterDataset(10)
    sampler = MySampler(5)
    dataloader = ds.dataloader.DataLoader(dataset, batch_size=None)
    for data in dataloader:
        print(data, type(data))


def test_dataloader_single_process_iteration_iterdataset_batchsampler():
    dataset = MyIterDataset(10)
    # sampler = MySampler(5)
    dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, drop_last=False)
    for data in dataloader:
        print(data, type(data))

    dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, drop_last=True)
    for data in dataloader:
        print(data, type(data))


def test_dataloader_single_process_iteration_iterdataset_batchsampler2():
    dataset = MyIterDataset(10)
    # sampler = MySampler(5)
    dataloader = ds.dataloader.DataLoader(dataset, batch_size=1, drop_last=False)
    for data in dataloader:
        print(data, type(data))


def test_dataloader_single_process_iteration_mapdataset_batchsampler():
    dataset = MyDataset(10)
    # sampler = MySampler(5)
    dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, drop_last=False)
    for data in dataloader:
        print(data, type(data))

    dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, drop_last=True)
    for data in dataloader:
        print(data, type(data))


def test_dataloader_single_process_iteration_mapdataset_batchsampler_shuffle():
    dataset = MyDataset(10)
    # sampler = MySampler(5)
    ms.set_seed(0)
    dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, shuffle=True, drop_last=False)
    for data in dataloader:
        print(data, type(data))

    ms.set_seed(1)
    dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, shuffle=True, drop_last=True)
    for data in dataloader:
        print(data, type(data))


def test_dataloader_single_process_iteration_iterdataset_batchsampler_shuffle():
    dataset = MyIterDataset(10)

    with pytest.raises(
        ValueError,
        match="DataLoader with IterableDataset: expected unspecified shuffle option, but got shuffle=True",
    ):
        dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, shuffle=True, drop_last=False)
        for data in dataloader:
            print(data, type(data))


def test_dataloader_single_process_iteration_mapdataset_sampler_shuffle():
    dataset = MyDataset(10)
    sampler = MySampler(5)

    with pytest.raises(
        ValueError, match="`shuffle` and `sampler` can not specify at the same time"
    ):
        dataloader = ds.dataloader.DataLoader(dataset, batch_size=3, shuffle=True, sampler=sampler)
        for data in dataloader:
            print(data, type(data))


class TestDataset(Dataset):
    def __init__(self, num_samples):
        super().__init__()
        self.num_samples = num_samples
        self.data = [idx for idx in range(num_samples)]

    def __getitem__(self, index):
        return np.array(self.data[index], dtype=np.uint8)

    def __len__(self):
        return self.num_samples


class TestIterableDataset(IterableDataset):
    def __init__(self, num_samples):
        super().__init__()
        self.data = [idx for idx in range(num_samples)]

    def __iter__(self):
        return iter(self.data)


class TestDataLoaderParamValidation:
    class NotInheritIterableDataset:
        def __iter__(self):
            return iter(range(10))

    class NotImplementGetitemDataset:
        def __len__(self):
            return 10

    @staticmethod
    def run_data_loader(**kwargs):
        if "dataset" not in kwargs:
            kwargs["dataset"] = TestDataset(10)
        loader = DataLoader(**kwargs)
        for _ in loader:
            pass

    @pytest.mark.parametrize("dataset", (NotInheritIterableDataset(), NotImplementGetitemDataset()))
    def test_dataloader_invalid_dataset(self, dataset):
        with pytest.raises(
            NotImplementedError, match=" should implement `__getitem__` method if it is map style"
        ):
            self.run_data_loader(dataset=dataset)

    @pytest.mark.parametrize(
        "batch_size_case",
        (
            (0.5, TypeError, "batch_size must be int"),
            (False, TypeError, "batch_size must be int"),
            (0, ValueError, "batch_size must be positive"),
        ),
    )
    def test_dataloader_invalid_batch_size(self, batch_size_case):
        batch_size, exception, msg = batch_size_case
        with pytest.raises(ValueError, match=msg):
            self.run_data_loader(batch_size=batch_size)

    @pytest.mark.parametrize("shuffle", (0.5, []))
    def test_dataloader_invalid_shuffle(self, shuffle):
        with pytest.raises(TypeError, match="shuffle must be bool"):
            self.run_data_loader(shuffle=shuffle)

    @pytest.mark.parametrize(
        "sampler_case",
        (
            (0.5, TypeError, "is not iterable"),
            ([[0], [1], [2]], TypeError, "list indices must be integers or slices, not list"),
        ),
    )
    def test_dataloader_invalid_sampler(self, sampler_case):
        sampler, exception, msg = sampler_case
        with pytest.raises(exception, match=msg):
            self.run_data_loader(sampler=sampler)

    @pytest.mark.parametrize(
        "batch_sampler_case",
        ((-1.0, TypeError, "is not iterable"), ([0, 1, 2], TypeError, "is not iterable")),
    )
    def test_dataloader_invalid_batch_sampler(self, batch_sampler_case):
        batch_sampler, exception, msg = batch_sampler_case
        with pytest.raises(exception, match=msg):
            self.run_data_loader(batch_sampler=batch_sampler)

    @pytest.mark.parametrize(
        "num_workers_case",
        (
            (-1, ValueError, "must be non-negative"),
            (0.5, TypeError, "num_workers must be int"),
            (True, TypeError, "num_workers must be int"),
        ),
    )
    def test_dataloader_invalid_num_workers(self, num_workers_case):
        num_workers, exception, msg = num_workers_case
        with pytest.raises(exception, match=msg):
            self.run_data_loader(num_workers=num_workers)

    @staticmethod
    def collate_fn_redundant_param(batch, redundant_param):
        return default_collate(batch), redundant_param

    @staticmethod
    def collate_fn_missing_param():
        return ms.Tensor([0])

    @pytest.mark.parametrize(
        "collate_fn_case",
        (
            (0.5, TypeError, "is not callable"),
            (collate_fn_redundant_param, TypeError, r"missing .* required positional argument"),
            (collate_fn_missing_param, TypeError, "takes .* positional arguments but .* was given"),
        ),
    )
    def test_dataloader_invalid_collate_fn(self, collate_fn_case):
        collate_fn, exception, msg = collate_fn_case
        with pytest.raises(exception, match=msg):
            self.run_data_loader(collate_fn=collate_fn)

    @pytest.mark.parametrize("pin_memory", (-1.0, 10, (0,)))
    def test_dataloader_invalid_pin_memory(self, pin_memory):
        with pytest.raises(TypeError, match="pin_memory must be bool"):
            self.run_data_loader(pin_memory=pin_memory)

    @pytest.mark.parametrize("drop_last", (0.5, 0, []))
    def test_dataloader_invalid_drop_last(self, drop_last):
        with pytest.raises(TypeError, match="drop_last must be bool"):
            self.run_data_loader(drop_last=drop_last)

    @pytest.mark.parametrize(
        "timeout_case",
        (
            ([], TypeError, "timeout must be int or float"),
            (False, TypeError, "timeout must be int or float"),
            (-3, ValueError, "timeout must be non-negative"),
        ),
    )
    def test_dataloader_invalid_timeout(self, timeout_case):
        timeout, exception, msg = timeout_case
        with pytest.raises(exception, match=msg):
            self.run_data_loader(timeout=timeout)

    @staticmethod
    def worker_init_fn_redundant_param(worker_id, redundant_param):
        return worker_id, redundant_param

    @staticmethod
    def worker_init_fn_missing_param():
        return None

    @pytest.mark.parametrize(
        "worker_init_fn_case",
        (
            (0.5, TypeError, "is not callable"),
            (worker_init_fn_redundant_param, TypeError, r"missing .* required positional argument"),
            (
                worker_init_fn_missing_param,
                TypeError,
                "takes .* positional arguments but .* was given",
            ),
        ),
    )
    def test_dataloader_invalid_worker_init_fn(self, worker_init_fn_case):
        worker_init_fn, exception, msg = worker_init_fn_case
        with pytest.raises(exception, match=msg):
            self.run_data_loader(collate_fn=worker_init_fn)

    @pytest.mark.parametrize(
        "multiprocessing_context_context",
        (
            (
                1,
                TypeError,
                "multiprocessing_context must be a valid start method or multiprocessing.context.BaseContext",
            ),
            ("context", ValueError, r"cannot find context for .*"),
            (
                multiprocessing,
                TypeError,
                "must be a valid start method or multiprocessing.context.BaseContext",
            ),
        ),
    )
    def test_dataloader_invalid_multiprocessing_context(self, multiprocessing_context_context):
        multiprocessing_context, exception, msg = multiprocessing_context_context
        with pytest.raises(exception, match=msg):
            self.run_data_loader(multiprocessing_context=multiprocessing_context, num_workers=1)

    def test_dataloader_multiprocessing_context_with_invalid_num_workers(self):
        with pytest.raises(
            ValueError,
            match="multiprocessing_context can only be specified when num_workers is greater then 0",
        ):
            self.run_data_loader(multiprocessing_context="fork", num_workers=0)

    @pytest.mark.parametrize(
        "multiprocessing_context",
        ("fork", multiprocessing.get_context("fork"), ms.multiprocessing.get_context("fork")),
    )
    def test_dataloader_warns_with_multiprocessing_fork(self, multiprocessing_context):
        self.run_data_loader(multiprocessing_context=multiprocessing_context, num_workers=1)

    @pytest.mark.parametrize("generator", (0.5, False))
    def test_dataloader_invalid_generator(self, generator):
        with pytest.raises(TypeError, match="generator must be mindspore.Generator"):
            self.run_data_loader(generator=generator)

    @pytest.mark.parametrize(
        "prefetch_factor_case",
        (
            (0.5, TypeError, "prefetch_factor must be int"),
            (False, TypeError, "prefetch_factor must be int"),
            (0, ValueError, "prefetch_factor must be positive"),
        ),
    )
    def test_dataloader_invalid_prefetch_factor(self, prefetch_factor_case):
        prefetch_factor, exception, msg = prefetch_factor_case
        with pytest.raises(exception, match=msg):
            self.run_data_loader(prefetch_factor=prefetch_factor, num_workers=1)

    @pytest.mark.parametrize("persistent_workers", (0.3, -1, []))
    def test_dataloader_invalid_persistent_workers(self, persistent_workers):
        with pytest.raises(TypeError, match="persistent_workers must be bool"):
            self.run_data_loader(persistent_workers=persistent_workers)

    def test_dataloader_persistent_workers_without_multiprocessing(self):
        with pytest.raises(
            ValueError,
            match="persistent_workers can only be specified when num_workers is greater than 0",
        ):
            self.run_data_loader(persistent_workers=True)

    @pytest.mark.parametrize("pin_memory_device", (0.1, 10, []))
    def test_dataloader_invalid_pin_memory_device(self, pin_memory_device):
        with pytest.raises(TypeError, match="pin_memory_device must be str"):
            self.run_data_loader(pin_memory_device=pin_memory_device, pin_memory=True)

    def test_dataloader_pin_memory_device_without_pin_memory(self):
        with pytest.raises(
            ValueError, match="pin_memory_device can only be specified when pin_memory is True"
        ):
            self.run_data_loader(pin_memory_device="gpu")

    @pytest.mark.parametrize("in_order", (-10, 3.5, ()))
    def test_dataloader_invalid_in_order(self, in_order):
        with pytest.raises(TypeError, match="in_order must be bool"):
            self.run_data_loader(in_order=in_order)


class TestDataLoader:
    def setup_class(self):
        pass

    def teardown_class(self):
        pass

    @pytest.mark.parametrize("drop_last", (False, True))
    @pytest.mark.parametrize("batch_size", (1, 5))
    def test_map_style_dataloader_len_with_batch_size(self, batch_size, drop_last):
        """Test enable pin_memory and check the result."""
        dataset_sizes = [batch_size - 1, batch_size, batch_size + 1]
        for dataset_size in dataset_sizes:
            data_loader = DataLoader(
                TestDataset(dataset_size), batch_size=batch_size, drop_last=drop_last
            )
            if drop_last:
                expected_len = dataset_size // batch_size
            else:
                expected_len = (dataset_size - 1) // batch_size + 1
            assert len(data_loader) == expected_len
            assert sum([1 for _ in data_loader]) == expected_len

    @pytest.mark.parametrize("persistent_workers", (True, False))
    def test_iterable_style_dataloader(self, persistent_workers):
        """Test enable pin_memory and check the result."""
        data_loader = DataLoader(
            TestIterableDataset(3), num_workers=1, persistent_workers=persistent_workers
        )
        for epoch in range(3):
            for index, data in enumerate(data_loader):
                assert data == ms.tensor([index])


class TestMultiprocessingDataLoader:
    def setup_class(self):
        self.data_loader = DataLoader(TestDataset(10), num_workers=2)

    def teardown_class(self):
        pass

    def test_torch_multiprocessing_fast_then_python_multiprocessing(self):
        """Test two multiprocessing context performance."""
        pass

    @pytest.mark.skip("Support on ascend and GPU.")
    @pytest.mark.parametrize("pin_memory", (False, True))
    def test_pin_memory(self, monkeypatch, pin_memory):
        """Test enable pin_memory and check the result."""
        monkeypatch.setattr(self.data_loader, "pin_memory", pin_memory)
        monkeypatch.setattr(self.data_loader, "pin_memory_device", "npu")
        for data in self.data_loader:
            assert data.is_pinned() == pin_memory

    @pytest.mark.parametrize("persistent_workers", (False, True))
    def test_persistent_workers(self, monkeypatch, persistent_workers):
        monkeypatch.setattr(TestDataset, "__getitem__", lambda *inputs: os.getpid())
        monkeypatch.setattr(
            self,
            "data_loader",
            DataLoader(TestDataset(1), num_workers=2, persistent_workers=persistent_workers),
        )
        worker_ids = []
        for epoch in range(2):
            for data in self.data_loader:
                worker_ids.append(data)
        assert (worker_ids[0] == worker_ids[1]) == persistent_workers

    def test_multiprocessing_data_loader(self):
        for epoch in range(3):
            result = []
            for data in self.data_loader:
                result.append(data)
            assert result == [ms.tensor([i], dtype=ms.uint8) for i in range(10)]

    def test_worker_raise_exception(self, monkeypatch):
        def mock_getitem(self, index):
            if get_worker_info().id == 1:
                raise RuntimeError("Worker 1 raises RuntimeError!")
            return np.array(self.data[index], dtype=np.uint8)

        monkeypatch.setattr(TestDataset, "__getitem__", mock_getitem)
        with pytest.raises(RuntimeError, match="Worker 1 raises RuntimeError!"):
            for _ in self.data_loader:
                pass

    def test_timeout(self, monkeypatch):
        def mock_getitem(self, index):
            time.sleep(5)
            return np.array(self.data[index], dtype=np.uint8)

        monkeypatch.setattr(TestDataset, "__getitem__", mock_getitem)
        monkeypatch.setattr(self.data_loader, "timeout", 3)
        with pytest.raises(RuntimeError, match="DataLoader get data timeout after 3 seconds"):
            for _ in self.data_loader:
                pass

    @pytest.mark.parametrize("in_order", (False, True))
    def test_in_order(self, monkeypatch, in_order):
        def mock_getitem(self, index):
            time.sleep(random.randint(0, 5))
            return np.array(self.data[index], dtype=np.uint8)

        monkeypatch.setattr(TestDataset, "__getitem__", mock_getitem)
        monkeypatch.setattr(self.data_loader, "num_workers", 10)
        monkeypatch.setattr(self.data_loader, "in_order", in_order)
        result = []
        for data in self.data_loader:
            result.append(data)
        assert (result == [ms.tensor([i], dtype=ms.uint8) for i in range(10)]) == in_order

    @pytest.mark.skip("Support on ascend and GPU.")
    def test_kill_pin_memory_thread(self, monkeypatch):
        """Test enable pin_memory and check the result."""
        monkeypatch.setattr(self.data_loader, "pin_memory", True)
        monkeypatch.setattr(self.data_loader, "pin_memory_device", "CPU")

        def mock_getitem(self, index):
            time.sleep(5)
            return np.array(self.data[index], dtype=np.uint8)

        monkeypatch.setattr(TestDataset, "__getitem__", mock_getitem)

        with pytest.raises(RuntimeError, match="Pin memory thread exited unexpectedly"):
            for _ in self.data_loader:
                self.data_loader._iterator._pin_memory_thread._stop()

    @pytest.mark.parametrize("sig", (signal.SIGKILL, signal.SIGTERM, signal.SIGINT))
    def test_kill_worker_process(self, monkeypatch, sig):
        def mock_getitem(self, index):
            time.sleep(1)
            return np.array(self.data[index], dtype=np.uint8)

        monkeypatch.setattr(TestDataset, "__getitem__", mock_getitem)
        monkeypatch.setattr(self.data_loader, "num_workers", 4)

        multiprocess_data_loader = iter(self.data_loader)
        worker_group = multiprocess_data_loader.data_workers
        assert len(worker_group) == 4
        with pytest.raises(RuntimeError, match=r"DataLoader worker .* exited unexpectedly"):
            for _ in multiprocess_data_loader:
                os.kill(worker_group[0].pid, sig)

    @pytest.mark.parametrize("sig", (signal.SIGKILL, signal.SIGTERM, signal.SIGINT))
    def test_kill_main_process(self, sig):
        script_path = os.path.join(os.path.dirname(__file__), "run_data_loader.py")
        process = subprocess.Popen(["python", script_path])
        time.sleep(3)
        assert psutil.pid_exists(process.pid)

        child_processes = []
        try:
            parent = psutil.Process(process.pid)
            child_processes = []
            while len(child_processes) == 0:
                child_processes = [child.pid for child in parent.children(recursive=True)]

            assert len(child_processes) == 8

            os.kill(process.pid, sig)
            process.wait(timeout=2)
            assert not psutil.pid_exists(process.pid)

            start_time = time.time()
            while time.time() - start_time < 5:
                remaining = [pid for pid in child_processes if psutil.pid_exists(pid)]
                if not remaining:
                    break
                time.sleep(0.1)
            else:
                alive = [pid for pid in child_processes if psutil.pid_exists(pid)]
                pytest.fail("Worker process is not finished: {}".format(alive))
        finally:
            if psutil.pid_exists(process.pid):
                os.kill(process.pid, signal.SIGKILL)
            for worker_pid in child_processes:
                if psutil.pid_exists(worker_pid):
                    os.kill(worker_pid, signal.SIGKILL)
