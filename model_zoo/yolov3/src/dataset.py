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

import os
import math
import random
from PIL import Image
import numpy as np
from pycocotools.coco import COCO
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
import copy
 
from model_zoo.yolov3.src.utils import get_interp_method, PIL_image_reshape
from model_zoo.yolov3.src.utils import bbox_iou, statistic_normalize_img
 
import mindspore.dataset as de
import mindspore.dataset.transforms.vision.c_transforms as CV

 
min_keypoints_per_image = 10
 
class DistributedSampler():
    def __init__(self, dataset_size, num_replicas=None, rank=None, shuffle=True):
        # dataset_size: num images in dataset
        # num_replicas: device_num
 
        if num_replicas is None:
            print("***********Setting world_size to 1 since it is not passed in ******************")
            num_replicas = 1
        if rank is None:
            print("***********Setting rank to 0 since it is not passed in ******************")
            rank = 0
        self.dataset_size = dataset_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(dataset_size * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        # total_size: drop image which can't be divided by device, left is total image size used to trained
        self.shuffle = shuffle
 
    def __iter__(self):
        # deterministically shuffle based on epoch
        if self.shuffle:
            indices = np.random.RandomState(seed=self.epoch).permutation(self.dataset_size)
            # np.array type. number from 0 to len(dataset_size)-1, used as index of dataset
            indices = indices.tolist()
            self.epoch += 1
            # change to list type
        else:
            indices = list(range(self.dataset_size))
 
        # add extra samples to make it evenly divisible
        indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size
 
        # subsample
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples
 
        return iter(indices)
 
    def __len__(self):
        return self.num_samples
         

def _rand(a=0., b=1.):
    return np.random.rand() * (b - a) + a
 

def _preprocess_true_boxes(true_boxes, anchors, in_shape, num_classes, max_boxes, label_smooth, label_smooth_factor=0.1):
        """
        Introduction
        ------------
            preprocess the ground truth box of the training data
        Parameters
        ----------
            true_boxes: ground truth box shape is[boxes, 5], x_min, y_min, x_max, y_max, class_id
        """
        anchors = np.array(anchors)
        num_layers = anchors.shape[0] // 3
        anchor_mask = [[6, 7, 8], [3, 4, 5], [0, 1, 2]]
        true_boxes = np.array(true_boxes, dtype='float32')
        # input_shape = np.array([in_shape, in_shape], dtype='int32')
        input_shape = np.array(in_shape, dtype='int32')
        boxes_xy = (true_boxes[..., 0:2] + true_boxes[..., 2:4]) // 2.
        # trans to box center point
        boxes_wh = true_boxes[..., 2:4] - true_boxes[..., 0:2]
        # input_shape is [h, w]
        true_boxes[..., 0:2] = boxes_xy / input_shape[::-1]
        true_boxes[..., 2:4] = boxes_wh / input_shape[::-1]
        # true_boxes = [xywh]
 
        grid_shapes = [input_shape // 32, input_shape // 16, input_shape // 8]
        # grid_shape [h, w]
        y_true = [np.zeros((grid_shapes[l][0], grid_shapes[l][1], len(anchor_mask[l]),
                            5 + num_classes), dtype='float32') for l in range(num_layers)]
        # y_true [gridy, gridx]
        # the dimension expansion here is for the later application of broadcasting to calculate the iou of each box's anchors in each figure.
        anchors = np.expand_dims(anchors, 0)
        anchors_max = anchors / 2.
        anchors_min = -anchors_max
        # because padding was done to the box before, all 0 lines need to be removed
        valid_mask = boxes_wh[..., 0] > 0
 
        wh = boxes_wh[valid_mask]
        if len(wh) != 0:
            # to apply broadcasting to expand the dimension
            wh = np.expand_dims(wh, -2)
            # wh shape is [box_num, 1, 2]
            # move to original point to compare, and choose the best layer-anchor to set
            boxes_max = wh / 2.
            boxes_min = -boxes_max
 
            intersect_min = np.maximum(boxes_min, anchors_min)
            intersect_max = np.minimum(boxes_max, anchors_max)
            intersect_wh = np.maximum(intersect_max - intersect_min, 0.)
            intersect_area = intersect_wh[..., 0] * intersect_wh[..., 1]
            box_area = wh[..., 0] * wh[..., 1]
            anchor_area = anchors[..., 0] * anchors[..., 1]
            iou = intersect_area / (box_area + anchor_area - intersect_area)
 
            # find the largest anchor box with iou of ground truth box,
            # then set the position of the ground turth box corresponding to different proportions to the ground truth box coordinates
            best_anchor = np.argmax(iou, axis=-1)
            for t, n in enumerate(best_anchor):
                for l in range(num_layers):
                    if n in anchor_mask[l]:
                        i = np.floor(true_boxes[t, 0] * grid_shapes[l][1]).astype('int32')  # grid_y
                        j = np.floor(true_boxes[t, 1] * grid_shapes[l][0]).astype('int32')  # grid_x
 
                        k = anchor_mask[l].index(n)
                        c = true_boxes[t, 4].astype('int32')
                        y_true[l][j, i, k, 0:4] = true_boxes[t, 0:4]
                        y_true[l][j, i, k, 4] = 1.
 
                        # lable-smooth
                        if label_smooth:
                            sigma = label_smooth_factor/(num_classes-1)
                            y_true[l][j, i, k, 5:] = sigma
                            y_true[l][j, i, k, 5+c] = 1-label_smooth_factor
                        else:
                            y_true[l][j, i, k, 5 + c] = 1.
 
        # pad_gt_boxes for avoiding dynamic shape
        pad_gt_box0 = np.zeros(shape=[max_boxes, 4], dtype=np.float32)
        pad_gt_box1 = np.zeros(shape=[max_boxes, 4], dtype=np.float32)
        pad_gt_box2 = np.zeros(shape=[max_boxes, 4], dtype=np.float32)
 
        mask0 = np.reshape(y_true[0][..., 4:5], [-1])
        gt_box0 = np.reshape(y_true[0][..., 0:4], [-1, 4])
        # gt_box [boxes, [x,y,w,h]]
        gt_box0 = gt_box0[mask0 == 1]
        # gt_box0: get all boxes which have object
        pad_gt_box0[:gt_box0.shape[0]] = gt_box0
        # gt_box0.shape[0]: total number of boxes in gt_box0
        # top N of pad_gt_box0 is real box, and after are pad by zero
 
        mask1 = np.reshape(y_true[1][..., 4:5], [-1])
        gt_box1 = np.reshape(y_true[1][..., 0:4], [-1, 4])
        gt_box1 = gt_box1[mask1 == 1]
        pad_gt_box1[:gt_box1.shape[0]] = gt_box1
 
        mask2 = np.reshape(y_true[2][..., 4:5], [-1])
        gt_box2 = np.reshape(y_true[2][..., 0:4], [-1, 4])
 
        gt_box2 = gt_box2[mask2 == 1]
        pad_gt_box2[:gt_box2.shape[0]] = gt_box2
        return y_true[0], y_true[1], y_true[2], pad_gt_box0, pad_gt_box1, pad_gt_box2
 

def _reshape_data(image, image_size):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    ori_w, ori_h = image.size
    ori_image_shape = np.array([ori_w, ori_h], np.int32)
    # original image shape fir:H sec:W
    h, w = image_size
    interp = get_interp_method(interp=9, sizes=(ori_h, ori_w, h, w))
    image = image.resize((w, h), PIL_image_reshape(interp))
    image_data = statistic_normalize_img(image, statistic_norm=True)

    if len(image_data.shape) == 2:
        image_data = np.expand_dims(image_data, axis=-1)
        image_data = np.concatenate([image_data, image_data, image_data], axis=-1)

    image_data = image_data.astype(np.float32)
    return image_data, ori_image_shape
 

def color_distortion(img, hue, sat, val):
    # img in range [0, 255]
    # we need img must in [0, 1] before color distortion
    img = img/255.
    hue = _rand(-hue, hue)
    sat = _rand(1, sat) if _rand() < .5 else 1 / _rand(1, sat)
    val = _rand(1, val) if _rand() < .5 else 1 / _rand(1, val)
    # do_hsv
    x = rgb_to_hsv(img)
    x[..., 0] += hue
    x[..., 0][x[..., 0] > 1] -= 1
    x[..., 0][x[..., 0] < 0] += 1
    x[..., 1] *= sat
    x[..., 2] *= val
    x[x > 1] = 1
    x[x < 0] = 0

    image_data = hsv_to_rgb(x)
    image_data *= 255.

    return image_data


def filp_PIL_image(img):
    return img.transpose(Image.FLIP_LEFT_RIGHT)
 

def convert_gray_to_color(img):
    if len(img.shape) == 2:
        img = np.expand_dims(img, axis=-1)
        img = np.concatenate([img, img, img], axis=-1)
    return img
 

def _is_iou_satisfied_constraint(min_iou, max_iou, box, crop_box):
    iou = bbox_iou(box, crop_box)
    if min_iou <= iou.min() and max_iou >= iou.max():
        return True
    else:
        return False
 

def _choose_candidate_by_constraints(max_trial, input_w, input_h, image_w, image_h, jitter, box, use_constraints):
    if use_constraints:
        constraints = (
            (0.1, None),
            (0.3, None),
            (0.5, None),
            (0.7, None),
            (0.9, None),
            (None, 1),
        )
    else:
        constraints = (
            (None, None),
        )

    # add default candidate
    candidates = [(0, 0, input_w, input_h)]
    for constraint in constraints:
        min_iou, max_iou = constraint
        min_iou = -np.inf if min_iou is None else min_iou
        max_iou = np.inf if max_iou is None else max_iou
 
        for _ in range(max_trial):
            # box_data should have at least one box
            new_ar = float(input_w) / float(input_h) * _rand(1 - jitter, 1 + jitter) / _rand(1 - jitter, 1 + jitter)
            scale = _rand(0.25, 2)
 
            if new_ar < 1:
                nh = int(scale * input_h)
                nw = int(nh * new_ar)
            else:
                nw = int(scale * input_w)
                nh = int(nw / new_ar)
 
            dx = int(_rand(0, input_w - nw))
            dy = int(_rand(0, input_h - nh))
 
            if len(box) >= 1:
                t_box = copy.deepcopy(box)
                t_box[:, [0, 2]] = t_box[:, [0, 2]] * float(nw) / float(image_w) + dx
                t_box[:, [1, 3]] = t_box[:, [1, 3]] * float(nh) / float(image_h) + dy
                # is it satisfied constrained? not satisfied will redo the crop
 
                crop_box = np.array((0, 0, input_w, input_h))
                if not _is_iou_satisfied_constraint(min_iou, max_iou, t_box, crop_box[np.newaxis]):
                    continue
                else:
                    candidates.append((dx, dy, nw, nh))
            else:
                raise Exception("!!! annotation box is less than 1")

    return candidates
 

def _correct_bbox_by_candidates(candidates, input_w, input_h, image_w, image_h, flip, box, box_data, allow_outside_center):
    while candidates:
        if len(candidates) > 1:
            # ignore default candidate which do not crop
            candidate = candidates.pop(np.random.randint(1, len(candidates)))
        else:
            candidate = candidates.pop(np.random.randint(0, len(candidates)))
        dx, dy, nw, nh = candidate
        t_box = copy.deepcopy(box)
        t_box[:, [0, 2]] = t_box[:, [0, 2]] * float(nw) / float(image_w) + dx
        t_box[:, [1, 3]] = t_box[:, [1, 3]] * float(nh) / float(image_h) + dy
        if flip:
            t_box[:, [0, 2]] = input_w - t_box[:, [2, 0]]
 
        if allow_outside_center:
            pass
        else:
            t_box = t_box[np.logical_and((t_box[:, 0] + t_box[:, 2])/2. >= 0., (t_box[:, 1] + t_box[:, 3])/2. >= 0.)]
            t_box = t_box[np.logical_and((t_box[:, 0] + t_box[:, 2]) / 2. <= input_w, (t_box[:, 1] + t_box[:, 3]) / 2. <= input_h)]
 
        # recorrect x, y for case x,y < 0 reset to zero, after dx and dy, some box can smaller than zero
        t_box[:, 0:2][t_box[:, 0:2] < 0] = 0
        # recorrect w,h not higher than input size
        t_box[:, 2][t_box[:, 2] > input_w] = input_w
        t_box[:, 3][t_box[:, 3] > input_h] = input_h
        box_w = t_box[:, 2] - t_box[:, 0]
        box_h = t_box[:, 3] - t_box[:, 1]
        # discard invalid box: w or h smaller than 1 pixel
        t_box = t_box[np.logical_and(box_w > 1, box_h > 1)]
 
        if t_box.shape[0] > 0:
            # break if number of find t_box
            box_data[: len(t_box)] = t_box
            return box_data, candidate
    raise Exception('all candidates can not satisfied re-correct bbox')
 

def _data_aug(image, box, jitter, hue, sat, val, image_input_size, max_boxes, max_trial=10):
    """Crop an image randomly with bounding box constraints.
 
        This data augmentation is used in training of
        Single Shot Multibox Detector [#]_. More details can be found in
        data augmentation section of the original paper.
        .. [#] Wei Liu, Dragomir Anguelov, Dumitru Erhan, Christian Szegedy,
           Scott Reed, Cheng-Yang Fu, Alexander C. Berg.
           SSD: Single Shot MultiBox Detector. ECCV 2016."""
 
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
 
    image_w, image_h = image.size
    input_h, input_w = image_input_size
 
    np.random.shuffle(box)
    if len(box) > max_boxes:
        box = box[:max_boxes]

    flip = _rand() < .5
    box_data = np.zeros((max_boxes, 5))
 
    candidates = _choose_candidate_by_constraints(use_constraints=False,
                                                  max_trial=max_trial,
                                                  input_w=input_w,
                                                  input_h=input_h,
                                                  image_w=image_w,
                                                  image_h=image_h,
                                                  jitter=jitter,
                                                  box=box)
    box_data, candidate = _correct_bbox_by_candidates(candidates=candidates,
                                                      input_w=input_w,
                                                      input_h=input_h,
                                                      image_w=image_w,
                                                      image_h=image_h,
                                                      flip=flip,
                                                      box=box,
                                                      box_data=box_data,
                                                      allow_outside_center=True)
    dx, dy, nw, nh = candidate
    interp = get_interp_method(interp=10)
    image = image.resize((nw, nh), PIL_image_reshape(interp))
    # place image, gray color as back graoud
    new_image = Image.new('RGB', (input_w, input_h), (128, 128, 128))
    new_image.paste(image, (dx, dy))
    image = new_image
 
    if flip:
        image = filp_PIL_image(image)
 
    image = np.array(image)
    image = convert_gray_to_color(image)
 
    image_data = color_distortion(image, hue, sat, val)
    image_data = statistic_normalize_img(image_data, statistic_norm=True)
 
    image_data = image_data.astype(np.float32)
    return image_data, box_data
 

def preprocess_fn(image, box, config, input_size):
    # config_anchors = config.anchor_scales
    # anchors = np.array([list(x) for x in config_anchors])
    max_boxes = config.max_box
    # num_classes = config.num_classes
    jitter = config.jitter
    hue = config.hue
    sat = config.saturation
    val = config.value
    image, anno =\
        _data_aug(image, box, jitter=jitter, hue=hue, sat=sat, val=val,
                  image_input_size=input_size, max_boxes=max_boxes)
    return image, anno


def reshape_fn(image, img_id, config):
    input_size = config.test_img_shape
    image, ori_image_shape = _reshape_data(image, image_size=input_size)
    return image, ori_image_shape, img_id         


def _has_only_empty_bbox(anno):
    return all(any(o <= 1 for o in obj["bbox"][2:]) for obj in anno)


def _count_visible_keypoints(anno):
    return sum(sum(1 for v in ann["keypoints"][2::3] if v > 0) for ann in anno)


def has_valid_annotation(anno):
    # if it's empty, there is no annotation
    if len(anno) == 0:
        return False

    # if all boxes have close to zero area, there is no annotation
    if _has_only_empty_bbox(anno):
        return False

    # keypoints task have a slight different critera for considering
    # if an annotation is valid
    if "keypoints" not in anno[0]:
        return True

    # for keypoint detection tasks, only consider valid images those
    # containing at least min_keypoints_per_image
    if _count_visible_keypoints(anno) >= min_keypoints_per_image:
        return True

    return False


class COCOYoloDataset():
    def __init__(self, root, ann_file, remove_images_without_annotations=True, filter_crowd_anno=True, is_training=True):
        self.coco = COCO(ann_file)
        self.root = root
        self.img_ids = list(sorted(self.coco.imgs.keys()))
        self.filter_crowd_anno = filter_crowd_anno
        self.is_training = is_training
 
        # filter images without any annotations
        if remove_images_without_annotations:
            img_ids = []
            for img_id in self.img_ids:
                ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=None)
                anno = self.coco.loadAnns(ann_ids)
                if has_valid_annotation(anno):
                    img_ids.append(img_id)
            self.img_ids = img_ids
 
        self.categories = {cat["id"]: cat["name"] for cat in self.coco.cats.values()}
 
        self.cat_ids_to_continuous_ids = {
            v: i for i, v in enumerate(self.coco.getCatIds())
        }
        self.continuous_ids_cat_ids = {
            v: k for k, v in self.cat_ids_to_continuous_ids.items()
        }
 
    def __getitem__(self, index):
        """
        Args:
            index (int): Index
 
        Returns:
            (img, target) (tuple): target is a dictionary contains "bbox", "segmentation" or "keypoints",
                generated by the image's annotation. img is a PIL image.
        """
        coco = self.coco
        img_id = self.img_ids[index]
        img_path = coco.loadImgs(img_id)[0]["file_name"]
        img = Image.open(os.path.join(self.root, img_path)).convert("RGB")
        if not self.is_training:
            return img, img_id
        else:
            ann_ids = coco.getAnnIds(imgIds=img_id)
            target = coco.loadAnns(ann_ids)
            # filter crowd annotations
            if self.filter_crowd_anno:
                annos = [anno for anno in target if anno["iscrowd"] == 0]
            else:
                annos = [anno for anno in target]
 
            target = {}
            boxes = [anno["bbox"] for anno in annos]
            target["bboxes"] = boxes
 
            classes = [anno["category_id"] for anno in annos]
            classes = [self.cat_ids_to_continuous_ids[cl] for cl in classes]
            target["labels"] = classes
 
            bboxes = target['bboxes']
            labels = target['labels']
            out_target = []
            for bbox, label in zip(bboxes, labels):
               tmp = []
                # convert to [x_min y_min x_max y_max]
                bbox = self._convetTopDown(bbox)
                tmp.extend(bbox)
                tmp.append(int(label))
                # tmp [x_min y_min x_max y_max, label]
                out_target.append(tmp)
            return img, out_target
 
    def __len__(self):
        return len(self.img_ids)
 
    def _convetTopDown(self, bbox):
        x_min = bbox[0]
        y_min = bbox[1]
        w = bbox[2]
        h = bbox[3]
        return [x_min, y_min, x_min+w, y_min+h]
 

class MultiScaleTrans(object):
    def __init__(self, config):
        self.config = config
        self.seed = 0
        self.size_list = []
        self.resize_rate = config.resize_rate
        self.dataset_size = config.dataset_size
        self.size_dict = {}
        self.seed_num = int(1e6)
        self.seed_list = self.generate_seed_list(seed_num=self.seed_num)
        self.resize_count_num = int(np.ceil(self.dataset_size / self.resize_rate))
 
    def generate_seed_list(self, init_seed=1234, seed_num=int(1e6), seed_range=(1, 1000)):
        seed_list = []
        random.seed(init_seed)
        for i in range(seed_num):
            seed = random.randint(seed_range[0], seed_range[1])
            seed_list.append(seed)
            # random.seed(seed)
        return seed_list
 
    def __call__(self, imgs, annos, batchInfo):
        epoch_num = batchInfo.get_epoch_num()
        size_idx = int(batchInfo.get_batch_num() / self.resize_rate)
        seed_key = self.seed_list[(epoch_num * self.resize_count_num + size_idx) % self.seed_num]
        ret_imgs = []
        ret_annos = []
 
        if self.size_dict.get(seed_key, None) is None:
            seed = random.seed(seed_key)
            new_size = random.choice(self.config.multi_scale)
            self.size_dict[seed] = new_size
        else:
            seed = seed_key
 
        input_size = self.size_dict[seed]
        for img, anno in zip(imgs, annos):
            img, anno = preprocess_fn(img, anno, self.config, input_size)
            ret_imgs.append(img.transpose(2, 0, 1).copy())
            ret_annos.append(anno)

        return np.array(ret_imgs), np.array(ret_annos)
 

def create_yolo_dataset(image_dir, anno_path, batch_size, max_epoch, device_num, rank, config=None, is_training=True, shuffle=True):
    if is_training:
        filter_crowd = True
        remove_empty_anno = True
    else:
        filter_crowd = False
        remove_empty_anno = False
 
    yolo_dataset = COCOYoloDataset(root=image_dir, ann_file=anno_path, filter_crowd_anno=filter_crowd,
                                   remove_images_without_annotations=remove_empty_anno, is_training=is_training)
    distributed_sampler = DistributedSampler(len(yolo_dataset), device_num, rank, shuffle=shuffle)
    hwc_to_chw = CV.HWC2CHW()
 
    config.dataset_size = len(yolo_dataset)
 
    if is_training:
        ds = de.GeneratorDataset(yolo_dataset, column_names=["image", "annotation"],
                                 sampler=distributed_sampler)
        multi_scale_trans = MultiScaleTrans(config)
        ds = ds.batch(batch_size, per_batch_map=multi_scale_trans, input_columns=['image', 'annotation'],
                      num_parallel_workers=8, drop_remainder=True)
    else:
        ds = de.GeneratorDataset(yolo_dataset, column_names=["image", "img_id"],
                                 sampler=distributed_sampler)
        compose_map_func = (lambda image, img_id: reshape_fn(image, img_id, config))
        ds = ds.map(input_columns=["image", "img_id"],
                    output_columns=["image", "image_shape", "img_id"],
                    columns_order=["image", "image_shape",  "img_id"],
                    operations=compose_map_func, num_parallel_workers=8)
        ds = ds.map(input_columns=["image"], operations=hwc_to_chw, num_parallel_workers=8)
        ds = ds.batch(batch_size, drop_remainder=True)

    ds = ds.repeat(max_epoch)
 
    return ds, len(yolo_dataset)
 

def batch_preprocess_true_box(annos, config, input_shape):
    batch_bbox_true_1 = []
    batch_bbox_true_2 = []
    batch_bbox_true_3 = []
    batch_gt_box1 = []
    batch_gt_box2 = []
    batch_gt_box3 = []
 
    for anno in annos:
        bbox_true_1, bbox_true_2, bbox_true_3, gt_box1, gt_box2, gt_box3 = \
            _preprocess_true_boxes(true_boxes=anno, anchors=config.anchor_scales, in_shape=input_shape,
                                    num_classes=config.num_classes, max_boxes=config.max_box,
                                    label_smooth=config.label_smooth, label_smooth_factor=config.label_smooth_factor)
        batch_bbox_true_1.append(bbox_true_1)
        batch_bbox_true_2.append(bbox_true_2)
        batch_bbox_true_3.append(bbox_true_3)
        batch_gt_box1.append(gt_box1)
        batch_gt_box2.append(gt_box2)
        batch_gt_box3.append(gt_box3)

    return np.array(batch_bbox_true_1), np.array(batch_bbox_true_2), np.array(batch_bbox_true_3), \
           np.array(batch_gt_box1), np.array(batch_gt_box2), np.array(batch_gt_box3)

