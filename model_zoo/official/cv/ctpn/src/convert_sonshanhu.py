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
from __future__ import division
import os
import shutil
import numpy as np
import json
from mindspore.mindrecord import FileWriter


def create_icdar_svt_label(train_data, img_format):
    image_files = []
    image_anno_dict = {}
    img_basenames = []
    for file_name in os.listdir(train_data):
        if file_name.endswith(img_format):
            img_basenames.append(os.path.basename(file_name))
    img_names = []
    for item in img_basenames:
        temp1, _ = os.path.splitext(item)
        img_names.append((temp1, item))
    for img, img_basename in img_names:
        image_path = train_data + '/' + img_basename
        annos = []
        file_name = img + ".json"
        file_path = os.path.join(train_data, file_name)
        with open(file_path, "r", encoding='GBK') as gt_file:
            gt = json.load(gt_file)
            #gt = json.loads(gt_file.decode("utf-8"))
        for img_each_label in gt["shapes"]:
            # print(img_each_label["points"])
            annos.append([img_each_label["points"][0][0], img_each_label["points"][0][1],
                          img_each_label["points"][1][0], img_each_label["points"][1][1]] + [1])
        if annos:
            image_anno_dict[image_path] = np.array(annos)
            image_files.append(image_path)
    return image_files, image_anno_dict


def rename_data(data_path):
    file_list = []
    index = 0
    index_map = {}
    for file in os.listdir(data_path):
        index += 1
        fname, ext = os.path.splitext(file)
        index_map[fname] = index

    for file, index in index_map.items():
        rename_img = "img_" + str(index) + img_format
        rename_txt = "img_" + str(index) + ".json"
        os.rename(os.path.join(data_path, file+img_format), os.path.join(data_path, rename_img))
        os.rename(os.path.join(data_path, file+".json"), os.path.join(data_path, rename_txt))

    print("[INFO] Rename completed!, total img is:", len(file_list))


def create_train_dataset(train_data, pretrain_dataset_path, task, img_format):
    rename_data(train_data)
    # pretrianing: coco, flick, icdar2013 train, icdar2015, svt
    icdar13_image_files, icdar13_anno_dict = create_icdar_svt_label(train_data, img_format)
    image_files = icdar13_image_files
    image_anno_dict = {**icdar13_anno_dict}
    if task == "train":
        data_to_mindrecord_byte_image(image_files, image_anno_dict, pretrain_dataset_path, \
                                      prefix="ctpn_pretrain.mindrecord", file_num=8)
    if task == "test":
        data_to_mindrecord_byte_image(image_files, image_anno_dict, pretrain_dataset_path, \
                                      prefix="ctpn_test.mindrecord", file_num=1)

        if os.path.exists("tmp/"):
            shutil.rmtree("tmp/")
        os.mkdir("tmp/")
        for image_file, image_points in image_anno_dict.items():
            image_name = os.path.split(image_file)[-1].split(img_format)[0]
            with open("tmp/gt_"+image_name+".txt", 'w') as img_f:
                for point in image_points.tolist():
                    pos = str(int(point[0])) + "," + str(int(point[1])) + "," + str(int(point[2])) + \
                          "," + str(int(point[3])) + ", \n"
                    img_f.write(pos)
        zip_command = "cd tmp/;zip -qr gt.zip gt_*.txt; mv gt.zip ../"
        if os.system(zip_command) == 0:
            print("Successful zip gt.zip")
        else:
            print("zip gt.zip failed")
        shutil.rmtree("tmp/")



def data_to_mindrecord_byte_image(image_files, image_anno_dict, dst_dir, prefix="cptn_mlt.mindrecord", file_num=1):
    """Create MindRecord file."""
    mindrecord_path = os.path.join(dst_dir, prefix)
    writer = FileWriter(mindrecord_path, file_num)

    ctpn_json = {
        "image": {"type": "bytes"},
        "annotation": {"type": "int32", "shape": [-1, 5]},
    }
    writer.add_schema(ctpn_json, "ctpn_json")
    for image_name in image_files:
        with open(image_name, 'rb') as f:
            img = f.read()
        annos = np.array(image_anno_dict[image_name], dtype=np.int32)
        print("img name is {}, anno is {}".format(image_name, annos))
        row = {"image": img, "annotation": annos}
        writer.write_raw_data([row])
    writer.commit()


if __name__ == "__main__":
    train_data = "data1/train/"
    pretrain_dataset_path = "data1/mindrecord_train/"
    task = "train"
    img_format = ".png"
    current_path = os.path.abspath(os.path.dirname(__file__))
    train_data = os.path.join(current_path, train_data)
    pretrain_dataset_path = os.path.join(current_path, pretrain_dataset_path)
    if os.path.exists(pretrain_dataset_path):
        shutil.rmtree(pretrain_dataset_path)
    os.mkdir(pretrain_dataset_path)
    create_train_dataset(train_data, pretrain_dataset_path, task, img_format)
