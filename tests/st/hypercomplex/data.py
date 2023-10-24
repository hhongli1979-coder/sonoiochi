import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torch
import numpy as np


class _MusicNetDataset:

    class _TestDataset(Dataset):

        SAMPLES_PER_FILE: int = 7500
        STEP_LEN: int = 128
        SAMPLE_FREQUENCY: int = 11000

        def __init__(self, ds: '_MusicNetDataset') -> None:
            self._ds = ds
            self._data = {}

        def __len__(self) -> int:
            return len(self._ds.test_idx) * self.SAMPLES_PER_FILE

        def __getitem__(self, idx: int) -> (torch.Tensor, torch.Tensor):
            return self._data.get(idx)

        def load(self) -> None:
            with open(self._ds.ds, 'rb') as f:
                data_file = np.load(f, allow_pickle=True, encoding='latin1')
                for file_no, file_idx in enumerate(self._ds.test_idx):
                    data_track = data_file[file_idx]
                    features = data_track[0]
                    labels = data_track[1]
                    for file_sample_no in range(self.SAMPLES_PER_FILE):
                        offset = self.SAMPLE_FREQUENCY + file_sample_no * self.STEP_LEN
                        inp = features[offset:offset + _MusicNetDataset.WINDOW_SIZE]
                        if self._ds.use_fourier:
                            inp = _MusicNetDataset.fft(inp)
                        inp = torch.tensor(inp, dtype=torch.float32)
                        # label stuff that's on in the center of the window
                        midpoint = offset + _MusicNetDataset.HALF_WINDOW_SIZE
                        output = [0.] * _MusicNetDataset.NUM_CLASSES
                        for label in labels[midpoint]:
                            note = label.data[1]
                        output[_MusicNetDataset.note_2_class(note)] = 1.
                        out = torch.tensor(output, dtype=torch.float32)
                        self._data[file_no * self.SAMPLES_PER_FILE + file_sample_no] = (inp, out)


    class _TrainDataset(Dataset):

        def __init__(self, ds: '_MusicNetDataset') -> None:
            self._ds = ds
            self._data = {}

        def __len__(self) -> int:
            return self._ds.get_train_batch_size() * self._ds.train_it

        def __getitem__(self, idx: int) -> (torch.Tensor, torch.Tensor):
            file_idx = self._ds.train_idx[idx % self._ds.get_train_batch_size()]
            data_track = self._data.get(file_idx)
            features = data_track[0]
            labels = data_track[1]
            midpoint = np.random.randint(
                _MusicNetDataset.HALF_WINDOW_SIZE,
                len(features) - _MusicNetDataset.HALF_WINDOW_SIZE
            )
            inp = features[
                midpoint - _MusicNetDataset.HALF_WINDOW_SIZE:
                midpoint + _MusicNetDataset.HALF_WINDOW_SIZE
            ].astype(np.float32)
            if self._ds.use_fourier:
                inp = _MusicNetDataset.fft(inp)
            inp = torch.tensor(inp, dtype=torch.float32)
            output = [0.] * _MusicNetDataset.NUM_CLASSES
            for label in labels[midpoint]:
                note = label.data[1]
                output[_MusicNetDataset.note_2_class(note)] = 1.
            out = torch.tensor(output, dtype=torch.float32)
            return inp, out

        def load(self) -> None:
            with open(self._ds.ds, 'rb') as f:
                data_file = np.load(f, allow_pickle=True, encoding='latin1')
                for file_idx in self._ds.train_idx:
                    self._data[file_idx] = list(data_file[file_idx])


    WINDOW_SIZE: int = 4096
    HALF_WINDOW_SIZE: int = WINDOW_SIZE // 2
    NUM_CLASSES: int = 84

    def __init__(self, dataset: str, train_iterations: int, use_fourier: bool) -> None:
        self.ds = dataset
        with open(dataset, 'rb') as f:
            all_idx = np.load(f, allow_pickle=True).keys()
        self.test_idx = ['2303', '2382', '1819']
        self.train_idx = [idx for idx in all_idx if idx not in self.test_idx]
        self.train_it = train_iterations
        self.use_fourier = use_fourier
        self.train_ds = _MusicNetDataset._TrainDataset(self)
        self.test_ds = _MusicNetDataset._TestDataset(self)

    @staticmethod
    def note_2_class(note: int) -> int:
        return note - 21

    @staticmethod
    def fft(x):
        out = np.zeros([2, *x.shape])
        data = np.fft.fft(x, axis=-1)
        out[0] = np.real(data)
        out[1] = np.imag(data)
        return out

    def load(self) -> None:
        self.train_ds.load()
        self.test_ds.load()

    def get_train_dataset(self) -> Dataset:
        return self.train_ds

    def get_train_batch_size(self) -> int:
        return len(self.train_idx)

    def get_test_dataset(self) -> Dataset:
        return self.test_ds


def prepare_musicnet(dataset_file: str,
                     train_iterations: int,
                     test_bs: int,
                     use_fourier: bool) -> (DataLoader, DataLoader):

    dataset = _MusicNetDataset(dataset_file, train_iterations, use_fourier)
    dataset.load()
    trainloader = DataLoader(dataset.get_train_dataset(), batch_size=dataset.get_train_batch_size(), shuffle=False)
    testloader = DataLoader(dataset.get_test_dataset(), batch_size=test_bs, shuffle=False)
    return trainloader, testloader


def preparing_without_val(dataset_dir, dataset, bs: int = 128):
    if dataset == 'ImageNet':
        num_classes = 1000
        print('==> Preparing ImageNet dataset..')
        transform_train = transforms.Compose([
            transforms.RandomCrop(224, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
            ])

        transform_test = transforms.Compose([
            transforms.ToTensor()
            ])

        trainset = torchvision.datasets.ImageNet(
            root='/home/huawei/data/', train=True, download=True, transform=transform_train)
        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=128, shuffle=True, num_workers=2)

        testset = torchvision.datasets.ImageNet(
            root='/home/huawei/data/', train=False, download=True, transform=transform_test)
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=100, shuffle=False, num_workers=2)
        return trainloader, testloader, num_classes
    if dataset == 'CIFAR-10':
        num_classes = 10
        print('==> Preparing CIFAR-10 dataset..')
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
            ])

        transform_test = transforms.Compose([
            transforms.ToTensor()
            ])

        trainset = torchvision.datasets.CIFAR10(
            root=dataset_dir, train=True, download=True, transform=transform_train)
        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=bs, shuffle=True, num_workers=2)

        testset = torchvision.datasets.CIFAR10(
            root=dataset_dir, train=False, download=True, transform=transform_test)
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=bs, shuffle=False, num_workers=2)
        return trainloader, testloader, num_classes
    if dataset == 'CIFAR-100':
        num_classes = 100
        print('==> Preparing CIFAR-100 dataset..')
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
            ])

        transform_test = transforms.Compose([
            transforms.ToTensor()
            ])
        trainset = torchvision.datasets.CIFAR100(
            root=dataset_dir, train=True, download=True, transform=transform_train)


        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=bs, shuffle=True, num_workers=2)

        testset = torchvision.datasets.CIFAR100(
            root=dataset_dir, train=False, download=True, transform=transform_test)
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=bs, shuffle=False, num_workers=2)
        return trainloader, testloader, num_classes
    if dataset == 'SVHN':
        num_classes = 10
        print('==> Preparing SVHN dataset..')
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
            ])
        transform_test = transforms.Compose([
            transforms.ToTensor()
            ])

        trainset = torchvision.datasets.SVHN(
            root=dataset_dir, split='train', download=True, transform=transform_train)
        trainloader = torch.utils.data.DataLoader(
            trainset, batch_size=bs, shuffle=True, num_workers=2)
        testset = torchvision.datasets.SVHN(
            root=dataset_dir, split='test', download=True, transform=transform_test)
        testloader = torch.utils.data.DataLoader(
            testset, batch_size=bs, shuffle=False, num_workers=2)
        return trainloader, testloader, num_classes
    raise ValueError(f'Unknown dataset: {dataset}')
