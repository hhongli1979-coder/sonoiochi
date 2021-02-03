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
import numpy as np
from numpy import random
import mmcv
import shutil
import mindspore.dataset as de
import mindspore.dataset.vision.c_transforms as C
import mindspore.dataset.transforms.c_transforms as CC
import mindspore.common.dtype as mstype
from mindspore.mindrecord import FileWriter
from src.config import config1 as config
from PIL import Image
def load_annoataion(p):
    bbox = []
    with open(p, "r") as f:
        lines = f.readlines()
    for line in lines:
        line = line.strip().split(",")
        x_min, y_min, x_max, y_max = map(int, line)
        bbox.append([x_min, y_min, x_max, y_max])
    return bbox

def create_coco_label():
    """Create image label."""
    image_files = []
    image_anno_dict = {}
    coco_root = config.coco_root
    data_type = config.coco_train_data_type
    from src.coco_text import COCO_Text
    anno_json = config.cocotext_json
    ct = COCO_Text(anno_json)
    image_ids = ct.getImgIds(imgIds=ct.train,
                             catIds=[('legibility', 'legible')])
    for img_id in image_ids:
        image_info = ct.loadImgs(img_id)[0]
        file_name = image_info['file_name'][15:]
        anno_ids = ct.getAnnIds(imgIds=img_id)
        anno = ct.loadAnns(anno_ids)
        image_path = os.path.join(coco_root, data_type, file_name)
        annos = []
        im = Image.open(image_path)
        width,height = im.size
        for label in anno:
            # if label["utf8_string"] != '':
            bbox = label["bbox"]
            bbox_width = int(bbox[2])
            bbox_height = int(bbox[3])
            if 60 * bbox_width < width:
                continue
            x1, x2 = int(bbox[0]), int(bbox[0] + bbox[2])
            y1, y2 = int(bbox[1]), int(bbox[1] + bbox[3])
            annos.append([x1, y1, x2, y2] + [1] + [int(0)])
        if len(annos) == 0:
            continue
        image_files.append(image_path)
        if annos:
            image_anno_dict[image_path] = np.array(annos)
        else:
            image_anno_dict[image_path] = np.array([0, 0, 0, 0, 0])
    return image_files, image_anno_dict

def Draw_BBox(root_dir):
    from PIL import Image, ImageDraw
    image_path = os.path.join(root_dir, "image/")
    label_path = os.path.join(root_dir, "label/")
    dst_dir = os.path.join(root_dir, "new_image")
    images= os.listdir(image_path)
    for image in images:
        print(image)
        label_file = label_path+image.split(".")[0]+".txt"
        bboxes = load_annoataion(label_file)
        image_file = image_path + image
        im = Image.open(image_file)
        draw = ImageDraw.Draw(im)
        for bbox in bboxes:
            gt_x1 = bbox[0]
            gt_y1 = bbox[1]
            gt_x2 = bbox[2]
            gt_y2 = bbox[3]
            draw.line([(gt_x1, gt_y1), (gt_x1, gt_y2), (gt_x2, gt_y2), (gt_x2, gt_y1), (gt_x1, gt_y1)], fill='green',
                      width=2)
            new_image_file = dst_dir + "/" + image
            im.save(new_image_file)

def data_to_mindrecord_byte_image(is_training=True, prefix="cptn_mlt.mindrecord", file_num=8):
    """Create MindRecord file."""
    mindrecord_dir = config.mindrecord_dir
    mindrecord_path = os.path.join(mindrecord_dir, prefix)
    writer = FileWriter(mindrecord_path, file_num)
    image_files, image_anno_dict = create_coco_label()

    ctpn_json = {
        "image": {"type": "bytes"},
        "annotation": {"type": "int32", "shape": [-1, 6]},
    }
    writer.add_schema(ctpn_json, "ctpn_json")

    for image_name in image_files:
        with open(image_name, 'rb') as f:
            img = f.read()
        annos = np.array(image_anno_dict[image_name], dtype=np.int32)
        row = {"image": img, "annotation": annos}
        writer.write_raw_data([row])
    writer.commit()

if __name__ == "__main__":
    '''
    image_files, image_anno_dict = create_coco_label()
    dst_dir = "/home/yongjie/qjw/workspace/dataset/coco_text/image/"
    label_dir = "/home/yongjie/qjw/workspace/dataset/coco_text/label/"
    for key, value in image_anno_dict.items():
        shutil.copy(key, dst_dir)
        label_file = os.path.basename(key).strip().replace(".jpg", ".txt")
        dst_label_file = os.path.join(label_dir, label_file)
        f = open(dst_label_file, "w")
        for label in value:
            if len(label) == 0:
                continue
            str_label = str(label[0]) + "," + str(label[1]) + "," + str(label[2]) + "," + str(label[3])
            f.write(str_label)
            f.write("\n")
        f.close()

    Draw_BBox("/home/yongjie/qjw/workspace/dataset/coco_text/")
    '''
    data_to_mindrecord_byte_image(prefix="ctpn_coco.mindrecord", file_num=8)