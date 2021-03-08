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
import json
import shutil
import numpy as np
from collections import defaultdict
from mindspore.mindrecord import FileWriter


def create_coco_format(label_path, data_path):
    with open(label_path, 'r') as data:
        json_file = json.load(data)

    filename_id = {}
    bbox_id = defaultdict(list)
    filename_bbox = {}
    image_files = []
    for name, info in json_file.items():
        if name == "images":
            for fileinfo in info:
                file_name = fileinfo["file_name"]
                full_file_name = os.path.join(data_path, file_name)
                filename_id[fileinfo["id"]] = full_file_name

        if name == "annotations":
            for bboxinfo in info:
                bbox = bboxinfo["bbox"]
                x, y, w, d = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                bbox_id[bboxinfo["image_id"]].append([x, y, x+w, y+d] + [1])

    for id, filename in filename_id.items():
        filename_bbox[filename] = np.array(bbox_id[id])
    return image_files, filename_bbox


def rename_data(data_path):
    index = 0
    index_map = {}
    for file in os.listdir(data_path):
        index += 1
        rename_img = "img_" + str(index)
        index_map[file] = rename_img

    print("[INFO] Rename completed!, total img is:", len(index_map))
    return index_map

def draw_image(image_anno_dict, save_path="./"):
    import cv2
    i=0
    save_path = "save_imgs/"
    for img_file, points in image_anno_dict.items():
        i += 1
        img = cv2.imread(img_file)
        img_name = os.path.split(img_file)[-1]
        print(img_name, i, len(image_anno_dict), i / len(image_anno_dict) * 100)
        for point in points.tolist():
            pos = str(point[0]) + " " + str(point[1]) + " " + str(point[2]) + " " + str(point[3])
            if isinstance(point[0], float) or isinstance(point[1], float) or \
                    isinstance(point[2], float) or isinstance(point[3], float):
                print(pos)
            cv2.putText(img, pos, (int(point[0]), int(point[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, color=(255, 0, 0), thickness=2)
            cv2.rectangle(img, (int(point[0]), int(point[1])), (int(point[2]), int(point[3])), (255, 0, 0), 3)
        cv2.imwrite(save_path + img_name, img)


def create_train_dataset(label_path, data_path, save_dataset_path, task, save_draw_path):
    index_map = rename_data(data_path)
    image_files, icdar13_anno_dict = create_coco_format(label_path, data_path)
    image_anno_dict = {**icdar13_anno_dict}
    draw_image(image_anno_dict, save_draw_path)
    if task == "train":
        data_to_mindrecord_byte_image(image_files, image_anno_dict, save_dataset_path, \
                                      prefix="ctpn_pretrain.mindrecord", file_num=8)
    if task == "test":
        data_to_mindrecord_byte_image(image_files, image_anno_dict, save_dataset_path, \
                                      prefix="ctpn_test.mindrecord", file_num=1)

    if os.path.exists("tmp/"):
        shutil.rmtree("tmp/")
    os.mkdir("tmp/")
    for image_file, image_points in image_anno_dict.items():
        image_file = os.path.split(image_file)[-1]
        with open("tmp/gt_" + index_map[image_file] + ".txt", 'w') as img_f:
            for point in image_points.tolist():
                pos = str(point[0]) + "," + str(point[1]) + "," + str(point[2]) + "," + str(point[3]) + ", \n"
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


def get_absolute_path(relative_path, mkdir_dir=False):
    current_path = os.path.abspath(os.path.dirname(__file__))
    absolute_path = os.path.join(current_path, relative_path)
    if not mkdir_dir:
        return absolute_path
    if os.path.exists(absolute_path):
        shutil.rmtree(absolute_path)
    os.mkdir(absolute_path)
    return absolute_path


if __name__ == "__main__":
    label_path = "annotations/instances_default.json"
    data_path = "images/"
    save_dataset_path = "mindrecord_train/"
    save_draw_path = "./"
    task = "train"

    label_path = get_absolute_path(label_path)
    data_path = get_absolute_path(data_path)
    save_dataset_path = get_absolute_path(save_dataset_path, True)
    create_train_dataset(label_path, data_path, save_dataset_path, task, save_draw_path)
