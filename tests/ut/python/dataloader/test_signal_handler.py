
import ctypes
import re
import traceback

import numpy as np

# from torch.utils.data import Dataset, DataLoader
from mindspore.dataset.dataloader import Dataset, DataLoader


class TestSignalHandlerDataset(Dataset):
    def __init__(self, process_fn):
        self.process_fn = process_fn
        self.num_samples = 10
        self.data = [idx for idx in range(self.num_samples)]

    def __getitem__(self, index):
        data = np.array(self.data[index], dtype=np.uint8)
        return self.process_fn(data)

    def __len__(self):
        return self.num_samples


class TestSignalHandler:
    def setup_class(self):
        pass

    def teardown_class(self):
        pass

    def test_segmentation_fault(self):
        def segment_fault_fn(data):
            ctypes.memmove(0, b"crash", 5)
            return data
        dataset = TestSignalHandlerDataset(segment_fault_fn)
        data_loader = DataLoader(dataset, num_workers=4)
        try:
            for _ in data_loader:
                pass
        except RuntimeError:
            tb_info = traceback.format_exc()
            assert re.search("DataLoader worker .* exited unexpectedly", tb_info)
            assert re.search("Dataset worker process .* core dumped: Segmentation fault", tb_info)

    def test_signal_abort(self):
        def abort_fn(data):
            ctypes.CDLL(None).abort()
            return data

        dataset = TestSignalHandlerDataset(abort_fn)
        data_loader = DataLoader(dataset, num_workers=4)
        try:
            for _ in data_loader:
                pass
        except RuntimeError:
            tb_info = traceback.format_exc()
            assert re.search("DataLoader worker .* exited unexpectedly", tb_info)
            assert re.search("Dataset worker process .* core dumped: Aborted", tb_info)
