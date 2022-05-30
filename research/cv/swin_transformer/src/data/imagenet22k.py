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
Data operations, will be used in train.py and eval.py
"""
import json
import os
import numpy as np
from io import BytesIO

import mindspore.dataset as de
import mindspore.dataset.transforms.c_transforms as C

from src.data.augment.mixup import Mixup
from PIL import Image

class IN22KDATASET:
    def __init__(self, args, ann_file='', transform=None, target_transform=None):
        super(IN22KDATASET, self).__init__()

        self.data_path = args.data_url
        self.ann_path = os.path.join(self.data_path, ann_file)
        self.transform = transform
        self.target_transform = target_transform
        self.database = json.load(open(self.ann_path))

    def _load_image(self, path):
        try:
            with open(path, 'rb') as f:
                im = f.read()
        except:
            print("ERROR IMG LOADED: ", path)
            img_bytes = BytesIO()
            im = np.random.rand(224, 224, 3) * 255
            im = Image.fromarray(np.uint8(im))
            im.save(img_bytes, format('JPEG'))
            img_bytes.seek(0)
            im = img_bytes.read()
        return im

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is class_index of the target class.
        """
        idb = self.database[index]

        # images
        images = self._load_image(self.data_path + '/' + idb[0])  # .convert('RGB')
        if self.transform is not None:
            images = self.transform(images)

        # target
        target = int(idb[1])
        if self.target_transform is not None:
            target = self.target_transform(target)

        return images, target

    def __len__(self):
        return len(self.database)


def get_rank_info():
    """
    get rank size and rank id
    """
    rank_size = int(os.environ.get("RANK_SIZE", 1))

    if rank_size > 1:
        from mindspore.communication.management import get_rank, get_group_size
        rank_size = get_group_size()
        rank_id = get_rank()
    else:
        rank_size = rank_id = None

    return rank_size, rank_id


def create_dataset_imagenet22k(ann_file, args, transform, training=True):
    print("Start create dataset for imagenet22k.", flush=True)
    imagenet22k = IN22KDATASET(ann_file=ann_file, args=args)
    device_num, rank_id = get_rank_info()
    shuffle = bool(training)
    dataset_column_names = ["image", "label"]
    if device_num == 1 or not training:
        data_set = de.GeneratorDataset(imagenet22k, column_names=dataset_column_names,
                                       num_parallel_workers=args.num_parallel_workers, shuffle=shuffle)
    else:
        data_set = de.GeneratorDataset(imagenet22k, column_names=dataset_column_names,
                                       num_parallel_workers=args.num_parallel_workers, shuffle=shuffle,
                                       num_shards=device_num, shard_id=rank_id)
    data_set = data_set.map(input_columns="image", num_parallel_workers=args.num_parallel_workers,
                            operations=transform)
    if (args.mix_up > 0. or args.cutmix > 0.) and not training:
        # if use mixup and not training(False), one hot val data label
        one_hot = C.OneHot(num_classes=args.num_classes)
        data_set = data_set.map(input_columns="label", num_parallel_workers=args.num_parallel_workers,
                                operations=one_hot)
    # apply batch operations
    data_set = data_set.batch(args.batch_size, drop_remainder=True,
                              num_parallel_workers=args.num_parallel_workers)

    if (args.mix_up > 0. or args.cutmix > 0.) and training:
        mixup_fn = Mixup(
            mixup_alpha=args.mix_up, cutmix_alpha=args.cutmix, cutmix_minmax=None,
            prob=args.mixup_prob, switch_prob=args.switch_prob, mode=args.mixup_mode,
            label_smoothing=args.label_smoothing, num_classes=args.num_classes)

        data_set = data_set.map(operations=mixup_fn, input_columns=["image", "label"],
                                num_parallel_workers=args.num_parallel_workers)

    return data_set
