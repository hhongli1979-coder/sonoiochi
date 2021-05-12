# Copyright 2021 Huawei Technologies Co., Ltd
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


import os
import cv2
import numpy as np
import mindspore.common.dtype as mstype
import mindspore.dataset as ds
import mindspore.dataset.vision.py_transforms as py_vision
from mindspore.dataset.transforms.py_transforms import Compose
import mindspore.dataset.transforms.c_transforms as c_transforms

from src.config import lightcnn_cfg as cfg


def img_loader(path):
    # img = Image.open(path).convert('L')
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return img


def list_reader(fileList):
    imgList = []
    with open(fileList, 'r') as file:
        for line in file.readlines():
            imgPath, label = line.strip().split(' ')
            imgList.append((imgPath, int(label)))
    return imgList


class ImageList:
    def __init__(self, root, fileList):
        self.root = root
        self.loader = img_loader
        self.imgList = list_reader(fileList)

    def __getitem__(self, index):
        imgPath, target = self.imgList[index]
        img = self.loader(os.path.join(self.root, imgPath))
        # target = np.array(target, np.float32)

        return img, target

    def __len__(self):
        return len(self.imgList)


def create_dataset(mode, data_url, data_list, batch_size, resize_size=144, input_size=128, num_of_workers=8, num_of_epoch=10):
    """
    create dataset for train or test
    """
    image_ops, shuffle, drop_last = None, None, None
    if mode == 'Train':
        shuffle = True
        drop_last = True
        image_ops = Compose([py_vision.ToPIL(),
                             py_vision.Resize(resize_size),
                             py_vision.RandomCrop(input_size),
                             py_vision.RandomHorizontalFlip(),
                             py_vision.ToTensor()])

    elif mode == 'Val':
        shuffle = False
        drop_last = False
        image_ops = Compose([py_vision.ToPIL(),
                             py_vision.Resize(resize_size),
                             py_vision.CenterCrop(input_size),
                             py_vision.ToTensor()])

    # label_ops = c_transforms.TypeCast(mstype.int32)

    dataset_generator = ImageList(root=data_url, fileList=data_list)
    dataset = ds.GeneratorDataset(dataset_generator, ["image", "label"], shuffle=shuffle)

    dataset = dataset.map(input_columns=["image"],
                          operations=image_ops,
                          num_parallel_workers=num_of_workers)

    # dataset = dataset.map(input_columns=["label"],
    #                       operations=label_ops,
    #                       num_parallel_workers=num_of_workers)

    # batch dealing
    dataset = dataset.batch(batch_size, num_parallel_workers=num_of_workers, drop_remainder=drop_last)
    dataset = dataset.repeat(1)

    return dataset


if __name__ == "__main__":
    import time
    dataset = create_dataset(mode='Train',
                             data_url='/home/zsy/data/FaceImageCroppedWithAlignment',
                             data_list='/home/zsy/data/MS-Celeb-1M_clean_list.txt',
                             batch_size=64,
                             num_of_workers=8,
                             num_of_epoch=10
                             )
    a = time.time()
    for data in dataset.create_dict_iterator():
        print(data["image"].shape, data["label"])
        # exit(0)
    print(time.time() - a)
