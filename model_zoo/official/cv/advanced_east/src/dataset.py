# Copyright 2020 Huawei Technologies Co., Ltd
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
dataset processing.
"""
import os
import numpy as np

import mindspore.dataset as de
import mindspore.dataset.vision.c_transforms as vision
from mindspore.mindrecord import FileWriter

from PIL import Image, ImageFile
from tqdm import tqdm

import src.config as cfg

ImageFile.LOAD_TRUNCATED_IMAGES = True

cfg = cfg.config


def transImage2Mind(mindrecord_filename, is_val=False):
    if os.path.exists(mindrecord_filename):
        os.remove(mindrecord_filename)
        os.remove(mindrecord_filename + ".db")

    writer = FileWriter(file_name=mindrecord_filename, shard_num=1)
    cv_schema = {"image": {"type": "float32", "shape": [256, 256, 3]}, "label": {"type": "float32", "shape": [7, 64, 64]}}
    writer.add_schema(cv_schema, "advancedEast dataset")

    if is_val:
        with open(os.path.join(cfg.data_dir, cfg.val_fname), 'r') as f_val:
            f_list = f_val.readlines()
    else:
        with open(os.path.join(cfg.data_dir, cfg.train_fname), 'r') as f_train:
            f_list = f_train.readlines()

    data = []
    for item in tqdm(f_list):
        img_filename = str(item).strip().split(',')[0]
        img_path = os.path.join(cfg.data_dir,
                                cfg.train_image_dir_name,
                                img_filename)

        img = Image.open(img_path)
        img = np.asarray(img)
        img = img / 127.5 - 1

        gt_file = os.path.join(cfg.data_dir,
                               cfg.train_label_dir_name,
                               img_filename[:-4] + '_gt.npy')
        labels = np.load(gt_file)
        data.append({"image": np.array(img).astype(np.float32),
                     "label": np.array(labels).astype(np.float32).transpose((2, 0, 1))})


        if len(data) == 32:
            writer.write_raw_data(data)
            data = []

    if len(data) > 0:
        writer.write_raw_data(data)
    writer.commit()

def load_adEAST_dataset(mindrecord_file, batch_size=64, device_num=8, rank_id=0,
                              is_training=True, num_parallel_workers=8):
    '''
    dataset_generator = GetDatasetGenerator()
    ds = de.GeneratorDataset(dataset_generator, column_names=['images', 'label'], num_shards=device_num,
                             shard_id=rank_id, num_parallel_workers=num_parallel_workers, shuffle=is_training)

    ds = ds.batch(batch_size, drop_remainder=True)
    batch_num = ds.get_dataset_size()
    return ds, batch_num

    '''
    ds = de.MindDataset(mindrecord_file, columns_list=["image", "label"], num_shards=device_num, shard_id=rank_id,
                        num_parallel_workers=8, shuffle=is_training)
    hwc_to_chw = vision.HWC2CHW()

    ds = ds.map(operations=[hwc_to_chw], input_columns=["image"], num_parallel_workers=num_parallel_workers)

    ds = ds.batch(batch_size, drop_remainder=True)
    batch_num = ds.get_dataset_size()
    ds = ds.shuffle(batch_num)
    return ds, batch_num
