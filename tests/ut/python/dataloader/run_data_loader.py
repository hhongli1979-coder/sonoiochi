import time

from torch.utils.data import DataLoader
import numpy as np
import torch


class TestDataset(torch.utils.data.Dataset):
    def __init__(self, num_samples):
        super().__init__()
        self.num_samples = num_samples
        self.data = [idx for idx in range(num_samples)]

    def __getitem__(self, index):
        time.sleep(5)
        return np.array(self.data[index], dtype=np.uint8)

    def __len__(self):
        return self.num_samples


def run_data_loader():
    data_loader = DataLoader(TestDataset(100), num_workers=8)
    print("begin process")
    for data in data_loader:
        pass
    print("finish process")


if __name__ == "__main__":
    run_data_loader()