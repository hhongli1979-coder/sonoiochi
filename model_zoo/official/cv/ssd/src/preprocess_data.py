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
"""Preprocessed data."""

import os
import json
import xml.etree.ElementTree as ET
import numpy as np
from mindspore.mindrecord import FileWriter
from .config import config

START_BOUNDING_BOX_ID = 1

def get(root, name):
    """Get XML node value."""
    return root.findall(name)

def get_and_check(root, name, length):
    """Get XML node value and check value"""
    nodes = root.findall(name)
    if nodes is None:
        raise NotImplementedError('Can not find %s in %s.' % (name, root.tag))
    if length > 0 and len(nodes) != length:
        raise NotImplementedError(
            'The size of %s is supposed to be %d, but is %d.' % (
                name, length, len(nodes)))
    if length == 1:
        nodes = nodes[0]
    return nodes

def get_filename_as_int(filename):
    """Parsing the file name"""
    try:
        filename = os.path.splitext(filename)[0]
        return int(filename)
    except:
        raise NotImplementedError(
            'Filename %s is supposed to be an integer.' % (filename))

def filter_out_xml_files(path):
    """Filtering out XML files"""
    f_list = []
    for i in os.listdir(path):
        if os.path.splitext(i)[1] == '.xml':
            f_list.append(i)
    return f_list

def generate_annotations(root, categories, json_dict, bnd_id):
    """Generate annotation information necessary for validation process"""
    filename = get_and_check(root, 'filename', 1).text
    image_id = get_filename_as_int(filename)
    size = get_and_check(root, 'size', 1)
    width = int(get_and_check(size, 'width', 1).text)
    height = int(get_and_check(size, 'height', 1).text)
    image = {'file_name': filename, 'height': height, 'width': width,
             'id': image_id}
    json_dict['images'].append(image)
    ## Currently we do not support segmentation
    for obj in get(root, 'object'):
        category = get_and_check(obj, 'name', 1).text
        if category not in categories.keys():
            new_id = len(categories)
            categories[category] = new_id
        category_id = categories[category]
        bndbox = get_and_check(obj, 'bndbox', 1)
        xmin = int(get_and_check(bndbox, 'xmin', 1).text) - 1
        ymin = int(get_and_check(bndbox, 'ymin', 1).text) - 1
        xmax = int(get_and_check(bndbox, 'xmax', 1).text)
        ymax = int(get_and_check(bndbox, 'ymax', 1).text)
        o_width = abs(xmax - xmin)
        o_height = abs(ymax - ymin)
        ann = {'area': o_width*o_height, 'iscrowd': 0, 'image_id':
               image_id, 'bbox': [xmin, ymin, o_width, o_height],
               'category_id': category_id, 'id': bnd_id, 'ignore': 0,
               'segmentation': []}
        json_dict['annotations'].append(ann)



def data_to_mindrecord(dataset="helmet", is_training=True, prefix="ssd.mindrecord", file_num=8):
    """Create MindRecord file."""
    mindrecord_dir = config.mindrecord_dir
    mindrecord_path = os.path.join(mindrecord_dir, prefix)
    writer = FileWriter(mindrecord_path, file_num)

    if is_training:
        data_type = config.train_data_type
    else:
        json_dict = {"images": [], "type": "instances", "annotations": [],
                     "categories": []}
        coco_root = config.coco_root
        data_type = config.val_data_type
        json_file = os.path.join(coco_root,
                                 config.instances_set.format(data_type))
        file_dir = os.path.split(json_file)[0]
        if not os.path.isdir(file_dir):
            os.makedirs(file_dir)
        bnd_id = START_BOUNDING_BOX_ID

    train_cls = config.coco_classes
    if dataset == "helmet":
        ori_dir = config.helmet_ori_dir
        xml_dir = os.path.join(ori_dir, data_type)
        img_dir = xml_dir
        file_name_len = 9
    elif dataset == "coccidia":
        ori_dir = config.coccidia_ori_dir
        xml_dir = os.path.join(ori_dir, data_type, "Annotations")
        img_dir = os.path.join(ori_dir, data_type, "Images")
        file_name_len = 8
    else:
        raise NotImplementedError(
            'dataset %s does not support.' % (dataset))

    # Classes need to train or test.
    train_cls_dict = {}
    for i, cls in enumerate(train_cls):
        train_cls_dict[cls] = i

    ssd_json = {
        "img_id": {"type": "int32", "shape": [1]},
        "image": {"type": "bytes"},
        "annotation": {"type": "int32", "shape": [-1, 5]},
    }

    writer.add_schema(ssd_json, "ssd_json")
    list_fp = filter_out_xml_files(xml_dir)
    for line in list_fp:
        line = line.strip()
        print("Processing %s" % (line))
        xml_f = os.path.join(xml_dir, line)
        tree = ET.parse(xml_f)
        root = tree.getroot()

        filename = get_and_check(root, 'filename', 1).text
        image_path = os.path.join(img_dir, str(filename).rjust(file_name_len, '0'))
        with open(image_path, 'rb') as file:
            img = file.read()
        img_id = get_filename_as_int(filename)
        img_id = np.array([img_id], dtype=np.int32)
        annos = []
        for obj in get(root, 'object'):
            category = get_and_check(obj, 'name', 1).text
            bndbox = get_and_check(obj, 'bndbox', 1)
            xmin = int(get_and_check(bndbox, 'xmin', 1).text) - 1
            ymin = int(get_and_check(bndbox, 'ymin', 1).text) - 1
            xmax = int(get_and_check(bndbox, 'xmax', 1).text)
            ymax = int(get_and_check(bndbox, 'ymax', 1).text)
            annos.append(list(map(round, [ymin, xmin, ymax, xmax])) + [
                train_cls_dict[category]])
        annos = np.array(annos, dtype=np.int32)
        row = {"img_id": img_id, "image": img, "annotation": annos}
        writer.write_raw_data([row])

        if not is_training:
            generate_annotations(root, train_cls_dict, json_dict, bnd_id)
            bnd_id = bnd_id + 1

    writer.commit()

    if not is_training:
        for cate, cid in train_cls_dict.items():
            cat = {'supercategory': 'none', 'id': cid, 'name': cate}
            json_dict['categories'].append(cat)
        json_fp = open(json_file, 'w')
        json_str = json.dumps(json_dict)
        json_fp.write(json_str)
        json_fp.close()
