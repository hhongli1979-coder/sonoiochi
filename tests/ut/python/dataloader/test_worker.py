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

import os

import numpy as np
import pytest
from numpy.random import bit_generator

from mindspore import tensor
from mindspore.dataset.dataloader import DataLoader, Dataset, IterableDataset, get_worker_info
from mindspore.dataset.dataloader._utils.worker import _generate_state, WorkerInfo, WorkerException


@pytest.mark.parametrize("base_seed", (0, 18))
@pytest.mark.parametrize("worker_id", (0, 1, 2))
def test_generate_state(base_seed, worker_id):
    state = _generate_state(base_seed, worker_id)
    np_state = bit_generator.SeedSequence(
        [worker_id, base_seed & 0xFFFFFFFF, base_seed >> 32, 0]
    ).generate_state(4)
    np.testing.assert_array_equal(np.array(state), np_state)


class TestWorkerInfoDataset(Dataset):
    def __init__(self, num_samples):
        super().__init__()
        self.num_samples = num_samples

    def __getitem__(self, index):
        return self.result

    def __len__(self):
        return self.num_samples


class TestWorkerInitFnDataset(IterableDataset):
    def __init__(self, num_samples):
        super().__init__()
        self.num_samples = num_samples
        self.start = 0
        self.end = num_samples
        self.step = 1

    def __iter__(self):
        return iter(range(self.start, self.end, self.step))


class TestWorker:
    def setup_class(self):
        pass

    def teardown_class(self):
        pass

    @pytest.mark.skip("Not support IterableDataset")
    def test_worker_init_fn(self):
        def worker_init_fn(worker_id):
            worker_info = get_worker_info()
            num_workers = worker_info.num_workers
            dataset = worker_info.dataset
            dataset.step = num_workers
            dataset.start = 0 + worker_id

        num_samples = 10
        dataset = TestWorkerInitFnDataset(num_samples)
        data_loader = DataLoader(dataset, num_workers=4, worker_init_fn=worker_init_fn)
        for index, data in enumerate(data_loader):
            assert data == tensor([index])

    def test_worker_info(self):
        def worker_init_fn(worker_id):
            worker_info = get_worker_info()
            assert worker_info.id == worker_id
            assert worker_info.num_workers == 2
            assert worker_info.seed == torch.initial_seed()
            assert worker_info.dataset.__class__ == TestWorkerInfoDataset
            worker_info.dataset.result = [worker_id, os.getpid()]

        dataset = TestWorkerInfoDataset(10)
        data_loader = DataLoader(dataset, num_workers=2, worker_init_fn=worker_init_fn)
        itr = iter(data_loader)
        assert get_worker_info() is None
        for data in itr:
            worker_id, worker_pid = data
            assert itr.data_workers[worker_id].pid == worker_pid
        assert not hasattr(dataset, "result")

    def test_worker_info_repr(self):
        worker_info = WorkerInfo(id=0, num_workers=4, seed=0, dataset=None)
        assert str(worker_info) == "WorkerInfo: {id: 0, num_workers: 4, seed: 0, dataset: None}"

    def test_worker_info_unmodifiable(self):
        worker_info = WorkerInfo(id=0, num_workers=4, seed=0, dataset=None)
        with pytest.raises(
            RuntimeError,
            match="Cannot modify the attributes of WorkerInfo object after initialization",
        ):
            worker_info.id = 2

    @pytest.mark.parametrize("exc_type", (ValueError, TypeError, RuntimeError, OSError))
    def test_worker_exception(self, exc_type):
        with pytest.raises(
            RuntimeError, match=r"DataLoader worker .* \(pid: .*\) caught .* with message"
        ):
            try:
                raise exc_type("We have trouble.")
            except Exception:
                worker_exception = WorkerException(worker_id=0)
                worker_exception.reraise()
