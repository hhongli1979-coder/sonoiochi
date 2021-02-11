import itertools

import numpy as np
import torch as T
import torchvision as TV

MEAN = 0.5
STD = 0.5

class BinaryNorm:
    def __call__(self, x):
        return x.round()*2 - 1

def create_mnist_dls(batch_size=32):
    tdl = T.utils.data.DataLoader(
        dataset=TV.datasets.MNIST(
            root='/opt/share/dataset',
            train=True,
            download=True,
            transform=TV.transforms.Compose([
                TV.transforms.RandomAffine(30, translate=(0.2,0.2), scale=(0.8,1.2), shear=20),
                TV.transforms.ToTensor(),
                # TV.transforms.Normalize(MEAN, STD)
                BinaryNorm(),
            ])),
        batch_size = batch_size,
        shuffle    = True,
        pin_memory = True,
        drop_last  = True,
    )
    vdl = T.utils.data.DataLoader(
        dataset=TV.datasets.MNIST(
            root='/opt/share/dataset',
            train=False,
            download=True,
            transform=TV.transforms.Compose([
                TV.transforms.ToTensor(),
                # TV.transforms.Normalize(MEAN, STD)
                BinaryNorm(),
            ])),
        batch_size = batch_size,
        shuffle    = True,
        pin_memory = True,
        drop_last  = True,
    )
    return tdl, vdl

class LENET5(T.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = T.nn.Conv2d(1, 6, 5)
        self.relu1 = T.nn.ReLU()
        self.pool1 = T.nn.MaxPool2d(2)
        self.conv2 = T.nn.Conv2d(6, 16, 5)
        self.relu2 = T.nn.ReLU()
        self.pool2 = T.nn.MaxPool2d(2)
        self.fc1 = T.nn.Linear(256, 120)
        self.relu3 = T.nn.ReLU()
        self.fc2 = T.nn.Linear(120, 84)
        self.relu4 = T.nn.ReLU()
        self.fc3 = T.nn.Linear(84, 10)
        self.relu5 = T.nn.ReLU()

    def forward(self, x, use_last=True):
        y = self.conv1(x)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.relu2(y)
        y = self.pool2(y)
        y = y.view(y.shape[0], -1)
        y = self.fc1(y)
        y = self.relu3(y)
        y = self.fc2(y)
        y = self.relu4(y)
        if use_last:
            y = self.fc3(y)
            y = self.relu5(y)
        return y

class Mod(T.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = T.nn.Conv2d(1,32,3,1,1)
        self.bn1 = T.nn.BatchNorm2d(32)
        self.c2 = T.nn.Conv2d(32,64,3,1,1)
        self.bn2 = T.nn.BatchNorm2d(64)
        self.c3 = T.nn.Conv2d(64,128,3,1,1)
        self.bn3 = T.nn.BatchNorm2d(128)
        self.c4 = T.nn.Conv2d(128,256,3,1,1)
        self.bn4 = T.nn.BatchNorm2d(256)
        self.c5 = T.nn.Conv2d(256,10,3,1,1)
    def forward(self, x, use_last=True):
        x = self.c1(x)
        x = self.bn1(x)
        x = T.nn.functional.relu(x)
        x = T.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.c2(x)
        x = self.bn2(x)
        x = T.nn.functional.relu(x)
        x = T.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.c3(x)
        x = self.bn3(x)
        x = T.nn.functional.relu(x)
        x = T.nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.c4(x)
        x = self.bn4(x)
        x = T.nn.functional.relu(x)
        if use_last:
            x = self.c5(x)
            x = T.nn.functional.avg_pool2d(x, kernel_size=3, stride=1)
            x = x.view(x.shape[0], x.shape[1])
        return x


class Head(T.nn.Module):
    def __init__(self, wayc):
        super().__init__()
        self.c5 = T.nn.Conv2d(256,10,3,1,1)
    def forward(self, x):
        x = self.c5(x)
        x = T.nn.functional.avg_pool2d(x, kernel_size=3, stride=1)
        x = x.view(x.shape[0], x.shape[1])
        return x



episodic_dataset = None
episodic_backbone = None
class EPISODIC_DATASET(T.utils.data.Dataset):
    def __init__(self, targets_ixs_dict, train, transform, dataset_type='emnist'):
        self.transform = transform
        self.targets_ixs_dict = targets_ixs_dict
        global episodic_dataset
        if episodic_dataset is None:            
            if dataset_type == 'emnist':
                print('using emnist', flush=True)
                dataset=TV.datasets.EMNIST(root='/opt/share/dataset', split='balanced', train=train, download=True)
            else:
                print('using jemnist', flush=True)
                dataset=TV.datasets.ImageFolder(root='/opt/share/dataset/JEMNIST', transform=TV.transforms.Grayscale())
            episodic_dataset = dataset
        else:
            dataset = episodic_dataset
        target_image_dict = {}
        for image, target in dataset:
            if target not in self.targets_ixs_dict:
                continue
            if target not in target_image_dict:
                target_image_dict[target] = []
            target_image_dict[target].append(image)
        self.images = []
        self.targets = []
        new_target = -1
        for target, ixs in self.targets_ixs_dict.items():
            new_target += 1
            for ix in ixs:
                image = target_image_dict[target][ix]
                self.images.append(image)
                self.targets.append(new_target)
    def __len__(self):
        return len(self.images)
    def __getitem__(self, ix):
        return self.transform(self.images[ix]), self.targets[ix]
            

def create_epoisodic_dls(wayc, shotc, batch_size_for_test=32, dataset_type='emnist'):
    if dataset_type == 'emnist':
        print('creating emnist dataset', flush=True)
        targets = np.random.permutation(36)[:wayc] + 10
        val_targets_ixs_dict = {target:range(2000) for target in targets} # use all test images for the target
        train_targets_ixs_dict = {target:np.random.permutation(100)[:shotc] for target in targets}
    else:
        print('creating jemnist dataset', flush=True)
        val_targets_ixs_dict = {}
        train_targets_ixs_dict = {}
        for c in range(3):
            p = np.random.permutation(15)
            train_targets_ixs_dict[c] = p[:shotc]
            val_targets_ixs_dict[c] = p[shotc:]

    vdl = T.utils.data.DataLoader(
        dataset    = EPISODIC_DATASET(
            targets_ixs_dict=val_targets_ixs_dict,
            train=True,
            transform=TV.transforms.Compose([
                TV.transforms.ToTensor(),
                # TV.transforms.Normalize(MEAN, STD)
                BinaryNorm(),
            ]),
            dataset_type = dataset_type,
        ),
        batch_size = batch_size_for_test,
        shuffle    = True,
        pin_memory = True,
        drop_last  = False,
    )
    tdl = T.utils.data.DataLoader(
        dataset    = EPISODIC_DATASET(
            targets_ixs_dict=train_targets_ixs_dict,
            train=False,
            transform=TV.transforms.Compose([
                TV.transforms.RandomAffine(30, translate=(0.2,0.2), scale=(0.8,1.2), shear=20),
                TV.transforms.ToTensor(),
                # TV.transforms.Normalize(MEAN, STD)
                BinaryNorm(),
            ]),
            dataset_type = dataset_type,
        ),
        batch_size = wayc*shotc,
        shuffle    = True,
        pin_memory = True,
        drop_last  = False,
    )
    return tdl, vdl

class Episode:
    def __init__(self, wayc, shotc, batch_size_for_test=32, backbone=None, dataset_type='emnist'):
        global episodic_backbone
        if backbone is not None:
            episodic_backbone = backbone
        else:
            backbone = episodic_backbone
            
        self.backbone = backbone
        self.head = Head(wayc)
        self.wayc = wayc
        self.shotc = shotc
        self.batch_size_for_test = batch_size_for_test
        self.tdl, self.vdl = create_epoisodic_dls(wayc, shotc, batch_size_for_test, dataset_type=dataset_type)
    def reset_head(self):
        self.head = Head(self.wayc)
    def train(self):
        xs = []
        ys = []
        opt = T.optim.SGD(
            itertools.chain(
                self.head.parameters(),
                # self.backbone.parameters()
            ),
            momentum=0.9,
            lr=0.01,
            weight_decay=1e-2,
        )
        self.head = self.head.train()
        for _ in range(150):
            for x,y in self.tdl:
                break
            xs.append(x)
            ys.append(y)
            opt.zero_grad()
            py = self.head(self.backbone(x, use_last=False))
            l = T.nn.functional.cross_entropy(py, y)
            l.backward()
            opt.step()
        return T.cat(xs), T.cat(ys)
    def test(self):
        self.head = self.head.eval()
        xs = []
        ys = []
        with T.no_grad():
            accs = []
            for x,y in self.vdl:
                xs.append(x)
                ys.append(y)
                py = self.head(self.backbone(x, use_last=False))
                acc = (py.max(1)[1] == y).float().mean().item()
                accs.append(acc)
        return T.cat(xs), T.cat(ys), np.mean(accs)