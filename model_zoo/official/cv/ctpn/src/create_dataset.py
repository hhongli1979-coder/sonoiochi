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
import shutil
from PIL import Image
from mindspore.mindrecord import FileWriter
from src.config import config1 as config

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
            bbox = label["bbox"]
            bbox_width = int(bbox[2])
            bbox_height = int(bbox[3])
            if 60 * bbox_width < width:
                continue
            x1, x2 = bbox[0], bbox[0] + bbox[2]
            y1, y2 = bbox[1], bbox[1] + bbox[3]
            annos.append([x1, y1, x2, y2] + [1])
        image_files.append(image_path)
        if annos:
            image_anno_dict[image_path] = np.array(annos)
        else:
            image_anno_dict[image_path] = np.array([0, 0, 0, 0, 0])
    return image_files, image_anno_dict

def create_anno_dataset_label(train_img_dirs, train_txt_dirs):
    image_files = []
    image_anno_dict = {}
    # read
    img_basenames = []
    for file in os.listdir(train_img_dirs):
        # Filter git file.
        if 'gif' not in file:
            img_basenames.append(os.path.basename(file))
    img_names = []
    for item in img_basenames:
        temp1, temp2 = os.path.splitext(item)
        img_names.append((temp1, item))
    for img,img_basename in img_names:
        image_path = train_img_dirs + '/' + img_basename
        annos = []
        if len(img) == 6 and '_' not in img_basename:
            gt = open(train_txt_dirs + '/' + img + '.txt').read().splitlines()
            if img.isdigit() and int(img) > 1200:
                continue
            for img_each_label in gt:
                spt = img_each_label.replace(',','').split(' ')
                if ' ' not in img_each_label:
                    spt = img_each_label.split(',')
                annos.append([spt[0], spt[1], str(int(spt[0]) + int(spt[2])), str(int(spt[1]) +  int(spt[3]))] + [1])
            image_files.append(image_path)
            if annos:
                image_anno_dict[image_path] = np.array(annos)
            else:
                image_anno_dict[image_path] = np.array([0, 0, 0, 0, 0])
    return image_files, image_anno_dict

def create_icdar_train_label(train_img_dirs, train_txt_dirs, prefix_gt=""):
    image_files = []
    image_anno_dict = {}
    for train_img_dir, train_txt_dir in zip(train_img_dirs, train_txt_dirs):
        img_basenames = []
        for file_name in os.listdir(train_img_dir):
            img_basenames.append(os.path.basename(file_name))

        img_names = []
        for item in img_basenames:
            temp1, temp2 = os.path.splitext(item)
            img_names.append((temp1, item))

        #for img_id in image_ids:
        for img,img_basename in img_names:
            image_path = train_img_dir + '/' + img_basename
            annos = []
            if prefix_gt != "":
                file_name = train_txt_dir + '/' + prefix_gt + img + '.txt'
            else:
                file_name = train_txt_dir + '/' + img + '.txt'
            gt = open(file_name, 'r', encoding='UTF-8-sig').read().splitlines()
            if len(gt) == 0:
                continue
            for img_each_label in gt:
                spt = img_each_label.replace(',','').split(' ')
                if ' ' not in img_each_label:
                    spt = img_each_label.split(',')
                annos.append([spt[0], spt[1], spt[2], spt[3]] + [1])
            image_files.append(image_path)
            if annos:
                image_anno_dict[image_path] = np.array(annos)
            else:
                image_anno_dict[image_path] = np.array([0, 0, 0, 0, 0])
    #print(image_anno_dict)
    return image_files, image_anno_dict

def create_train_dataset(dataset_type):
    image_files = []
    image_anno_dict = {}
    if dataset_type == "pretraining":
        # icdar2013, coco, flick
        coco_image_files, coco_anno_dict = create_coco_label()
        flick_image_files, flick_anno_dict = create_anno_dataset_label("/home/yongjie/qjw/workspace/dataset/word_img/", "/home/yongjie/qjw/workspace/dataset/word_annotation/")
        icdar11_image_files, icdar11_anno_dict = create_icdar_train_label(["/home/yongjie/qjw/workspace/dataset/ICDAR_2011/train/"], ["/home/yongjie/qjw/workspace/dataset/ICDAR_2011/train_label/"], "gt_")
        icdar13_image_files, icdar13_anno_dict = create_icdar_train_label(["/home/yongjie/qjw/workspace/dataset/ICDAR_2013/train/"], ["/home/yongjie/qjw/workspace/dataset/ICDAR_2013/train_label/"], "gt_img_")
        icdar15_image_files, icdar15_anno_dict = create_icdar_train_label(["/home/yongjie/qjw/workspace/dataset/ICDAR_2015/train/"], ["/home/yongjie/qjw/workspace/dataset/ICDAR_2015/train_label_new/"], "gt_")
        image_files = coco_image_files + flick_image_files + icdar11_image_files + icdar13_image_files + icdar15_image_files
        image_anno_dict = {**coco_anno_dict, **flick_anno_dict, **icdar11_image_files, **icdar13_anno_dict, **icdar15_anno_dict}
        data_to_mindrecord_byte_image(image_files, image_anno_dict, config.pretrain_dataset_path, prefix="ctpn_pretrain.mindrecord", file_num=8)
    elif dataset_type == "finetune":
        # finetune: icdar2013, flick
        flick_image_files, flick_anno_dict = create_anno_dataset_label("/home/yongjie/qjw/workspace/dataset/word_img/", "/home/yongjie/qjw/workspace/dataset/word_annotation/")
        icdar11_image_files, icdar11_anno_dict = create_icdar_train_label(["/home/yongjie/qjw/workspace/dataset/ICDAR_2011/train/"], ["/home/yongjie/qjw/workspace/dataset/ICDAR_2011/train_label/"], "gt_")
        icdar13_image_files, icdar13_anno_dict = create_icdar_train_label(["/home/yongjie/qjw/workspace/dataset/ICDAR_2013/train/"], ["/home/yongjie/qjw/workspace/dataset/ICDAR_2013/train_label/"], "gt_img_")
        image_files = flick_image_files + icdar11_image_files + icdar13_image_files
        image_anno_dict = {**flick_anno_dict, **icdar11_anno_dict, **icdar13_anno_dict}
        data_to_mindrecord_byte_image(image_files, image_anno_dict, config.finetune_dataset_path,
                                      prefix="ctpn_finetune.mindrecord", file_num=8)
    elif dataset_type == "test":
        # icdar2013 test
        icdar_image_files, icdar_anno_dict = create_icdar_train_label(["/home/yongjie/qjw/workspace/dataset/ICDAR_2013/test/"], ["/home/yongjie/qjw/workspace/dataset/ICDAR_2013/test_label/"])
        data_to_mindrecord_byte_image(image_files, image_anno_dict, config.test_dataset_path,
                                      prefix="ctpn_test.mindrecord", file_num=1)
    else:
        print("dataset_type should be pretraining, finetune, test")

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
        #img_name = os.path.basename(image_name)
        annos = np.array(image_anno_dict[image_name], dtype=np.int32)
        print("img name is {}, anno is {}".format(image_name, annos))
        row = {"image": img, "annotation": annos}
        writer.write_raw_data([row])
    writer.commit()

def deal_icdar15_dataset_label(src_path, target_path):
    anno_file = os.listdir(src_path)
    annos = {}
    # read
    for file in anno_file:
        gt = open(os.path.join(src_path, file), 'r', encoding='UTF-8-sig').read().splitlines()
        label_list = []
        label_name = os.path.basename(file)
        for each_label in gt:
            print(file)
            spt = each_label.split(',')
            print(spt)
            if "###" in spt[8]:
                continue
            else:
                x1 = min(int(spt[0]), int(spt[6]))
                y1 = min(int(spt[1]), int(spt[3]))
                x2 = max(int(spt[2]), int(spt[4]))
                y2 = max(int(spt[5]), int(spt[7]))
                label_list.append([x1, y1, x2, y2])
        annos[label_name] = label_list
    # write
    for label_file, pos in annos.items():
        tgt_anno_file = os.path.join(target_path, label_file)
        f = open(tgt_anno_file, 'w', encoding='UTF-8-sig')
        for tgt_label in pos:
            str_pos = str(tgt_label[0]) + ',' + str(tgt_label[1]) + ',' + str(tgt_label[2]) + ',' + str(tgt_label[3])
            f.write(str_pos)
            f.write("\n")
        f.close()

def Draw_BBox(root_dir):
    from PIL import Image, ImageDraw
    image_path = os.path.join(root_dir, "image/")
    label_path = os.path.join(root_dir, "label/")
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
            new_image_file = "./new_image/" + image
            im.save(new_image_file)

if __name__ == "__main__":
    create_train_dataset("pretraining")
    #create_train_dataset("finetune")
    #create_train_dataset("test")