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
# ===========================================================================

'''
    Preprocess Pix2Pix dataset.
'''

import os
import numpy as np
from PIL import Image
import mindspore
from mindspore import dataset as de
import mindspore.dataset.vision.c_transforms as C

class pix2pixDataset():
    '''
        Define train dataset.
    '''
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.list_files = os.listdir(self.root_dir)
        self.list_files.sort(key=lambda x: int(x[:-4]))
        print(self.list_files)

    def __len__(self):
        return len(self.list_files)

    def __getitem__(self, index):
        img_file = self.list_files[index]
        img_path = os.path.join(self.root_dir, img_file)
        # image = np.array(Image.open(img_path).convert('RGB'))
        # input_image = image[:, 256:, :]
        # target_image = image[:, :256, :]
        AB = Image.open(img_path).convert('RGB')
        w, h = AB.size
        # print(w)
        w2 = int(w / 2)
        A = AB.crop((w2, 0, w, h))
        B = AB.crop((0, 0, w2, h))
        # print("修改前：", A.size)
        A = A.resize((286, 286))
        B = B.resize((286, 286))
        # print("修改后：", A.size)
        transform_params = get_params(A.size)
        A_crop = crop(A, transform_params, size=256)
        B_crop = crop(B, transform_params, size=256)
        # print(A_crop.size)
        return A_crop, B_crop

def get_params(size=(256, 256)):
    '''
        Get parameters from images.
    '''
    w, h = size
    new_h = h
    new_w = w
    new_h = new_w = 286      # opt.load_size

    x = np.random.randint(0, np.maximum(0, new_w - 256))
    y = np.random.randint(0, np.maximum(0, new_h - 256))

    # return {'crop_pos': (x, y)}
    return (x, y)

def crop(img, pos, size=256):
    '''
        Crop the images.
    '''
    ow = oh = 286
    x1, y1 = pos
    tw = th = size
    if (ow > tw or oh > th):
        img = img.crop((x1, y1, x1 + tw, y1 + th))
        return img
    return img

def sync_random_Horizontal_Flip(input_images, target_images):
    '''
      Randomly flip the input images and the target images.
    '''
    # PIL  PIL
    # seed = np.random.randint(10000)
    # seed = np.array(input_images).astype(np.int32).flatten().tolist()[0]
    seed = np.random.randint(0, 2000000000)
    mindspore.set_seed(seed)
    op = C.RandomHorizontalFlip(prob=0.5)
    out_input = op(input_images)
    mindspore.set_seed(seed)
    op = C.RandomHorizontalFlip(prob=0.5)
    out_target = op(target_images)
    return out_input, out_target

def create_train_dataset(dataset):
    '''
      Create train dataset.
    '''

    mean = [0.5 * 255] * 3
    std = [0.5 * 255] * 3

    trans = [
        C.Normalize(mean=mean, std=std),
        C.HWC2CHW()
    ]

    train_ds = de.GeneratorDataset(dataset, column_names=["input_images", "target_images"], shuffle=False)

    # train_ds = train_ds.map(operations=[sync_random_resize_crop], input_columns=["input_images", "target_images"])
    train_ds = train_ds.map(operations=[sync_random_Horizontal_Flip], input_columns=["input_images", "target_images"])

    train_ds = train_ds.map(operations=trans, input_columns=["input_images"])
    train_ds = train_ds.map(operations=trans, input_columns=["target_images"])

    train_ds = train_ds.batch(1, drop_remainder=True)
    train_ds = train_ds.repeat(1)

    return train_ds


class pix2pixDataset_val():
    '''
       Define val dataset.
    '''
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.list_files = os.listdir(self.root_dir)
        self.list_files.sort(key=lambda x: int(x[:-4]))
        print(self.list_files)

    def __len__(self):
        return len(self.list_files)

    def __getitem__(self, index):
        img_file = self.list_files[index]
        img_path = os.path.join(self.root_dir, img_file)
        # image = np.array(Image.open(img_path).convert('RGB'))
        # input_image = image[:, 256:, :]
        # target_image = image[:, :256, :]
        AB = Image.open(img_path).convert('RGB')
        w, h = AB.size
        # print("w:", w)
        w2 = int(w / 2)
        A = AB.crop((w2, 0, w, h))
        B = AB.crop((0, 0, w2, h))
        # print("A:", A.size)
        return A, B

        # 裁剪得到的验证集
        # transform_params = get_params(A.size)
        # A_crop = crop(A, transform_params, size=256)
        # B_crop = crop(B, transform_params, size=256)
        # # print("A_crop", A_crop.size)
        # return A_crop, B_crop

def create_val_dataset(dataset):
    '''
      Create val dataset.
    '''

    mean = [0.5 * 255] * 3
    std = [0.5 * 255] * 3

    trans = [
        C.Resize((256, 256)),
        C.Normalize(mean=mean, std=std),
        C.HWC2CHW()
    ]

    val_ds = de.GeneratorDataset(dataset, column_names=["input_images", "target_images"], shuffle=False)

    # val_ds = val_ds.map(operations=[sync_random_resize_crop], input_columns=["input_images", "target_images"])
    # val_ds = val_ds.map(operations=[sync_random_Horizontal_Flip], input_columns=["input_images", "target_images"])

    val_ds = val_ds.map(operations=trans, input_columns=["input_images"])
    val_ds = val_ds.map(operations=trans, input_columns=["target_images"])
    val_ds = val_ds.batch(1, drop_remainder=True)
    val_ds = val_ds.repeat(1)

    return val_ds
