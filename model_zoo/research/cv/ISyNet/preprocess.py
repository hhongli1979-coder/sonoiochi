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
"""train resnet."""
import os
import argparse
from src.dataset import create_dataset1 as create_dataset
#from src.model_utils.config import config

PARSER = argparse.ArgumentParser(description="IsyNet preprocess")
PARSER.add_argument("--data_path", type=str, required=True, help="data path.")
PARSER.add_argument("--output_path", type=str, required=True, help="output path.")
ARGS = PARSER.parse_args()

if __name__ == '__main__':
    # create dataset
    DATASET = create_dataset(dataset_path=ARGS.data_path, do_train=False, batch_size=1,
                             target="Ascend")
    STEP_SIZE = DATASET.get_dataset_size()

    IMG_PATH = os.path.join(ARGS.output_path, "img_data")
    LABEL_PATH = os.path.join(ARGS.output_path, "label")
    os.makedirs(IMG_PATH)
    os.makedirs(LABEL_PATH)

    for idx, data in enumerate(DATASET.create_dict_iterator(output_numpy=True, num_epochs=1)):
        img_data = data["image"]
        img_label = data["label"]

        file_name = "imagenet_" + str(idx) + ".bin"
        img_file_path = os.path.join(IMG_PATH, file_name)
        img_data.tofile(img_file_path)

        label_file_path = os.path.join(LABEL_PATH, file_name)
        img_label.tofile(label_file_path)

    print("=" * 20, "export bin files finished", "=" * 20)
