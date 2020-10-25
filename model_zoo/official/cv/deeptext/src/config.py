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
#" :===========================================================================
"""
network config setting, will be used in train.py and eval.py
"""
from easydict import EasyDict as ed

config = ed({
    "img_width": 960,
    "img_height": 576,
    "keep_ratio": False,
    "flip_ratio": 0.0,
    "photo_ratio": 0.0,
    "expand_ratio": 0.0,

    # anchor
    #"feature_shapes": [(96, 160), (48, 80)],
    "feature_shapes": [(36, 60)],
    "anchor_scales": [2, 3, 4, 5],
    "anchor_ratios": [0.2, 0.5, 0.8, 1.0, 1.2, 1.5],
    "anchor_strides": [16],
    "num_anchors": 3 * 8,


    # rpn
    "rpn_in_channels": 512,
    "rpn_feat_channels": 640,
    "rpn_loss_cls_weight": 1.0,
    "rpn_loss_reg_weight": 3.0,
    "rpn_cls_out_channels": 1,
    "rpn_target_means": [0., 0., 0., 0.],
    "rpn_target_stds": [1.0, 1.0, 1.0, 1.0],

    # bbox_assign_sampler
    "neg_iou_thr": 0.3,
    "pos_iou_thr": 0.5,
    "min_pos_iou": 0.3,
    #"num_bboxes": 69120,
    "num_bboxes": 51840,
    "num_gts": 128,
    "num_expected_neg": 256,
    "num_expected_pos": 128,

    # proposal
    "activate_num_classes": 2,
    "use_sigmoid_cls": True,

    # roi_align
    "roi_layer": dict(type='RoIAlign', out_size=7, sample_num=2),

    # bbox_assign_sampler_stage2
    "neg_iou_thr_stage2": 0.2,
    "pos_iou_thr_stage2": 0.5,
    "min_pos_iou_stage2": 0.5,
    "num_bboxes_stage2": 2000,
    "use_ambigous_sample": True,
    "num_expected_pos_stage2": 128,
    "num_expected_amb_stage2": 128,
    "num_expected_neg_stage2": 640,
    "num_expected_total_stage2": 640,

    # rcnn
    "rcnn_in_channels": 512,
    "rcnn_fc_out_channels": 4096,
    "rcnn_loss_cls_weight": 1,
    "rcnn_loss_reg_weight": 1,
    "rcnn_target_means": [0., 0., 0., 0.],
    "rcnn_target_stds": [0.1, 0.1, 0.2, 0.2],

    # train proposal
    "rpn_proposal_nms_across_levels": False,
    "rpn_proposal_nms_pre": 2000,
    "rpn_proposal_nms_post": 2000,
    "rpn_proposal_max_num": 2000,
    "rpn_proposal_nms_thr": 0.7,
    "rpn_proposal_min_bbox_size": 0,

    # test proposal
    "rpn_nms_across_levels": False,
    "rpn_nms_pre": 200,
    "rpn_nms_post": 200,
    "rpn_max_num": 200,
    "rpn_nms_thr": 0.7,
    "rpn_min_bbox_min_size": 0,
    "test_score_thr": 0.05,
    "test_iou_thr": 0.5,
    "test_max_per_img": 100,
    "test_batch_size": 2,

    "rpn_head_loss_type": "CrossEntropyLoss",
    "rpn_head_use_sigmoid": True,
    "rpn_head_weight": 1.0,

    # LR
    "base_lr": 0.002,
    "base_step": 997 * 8,
    "total_epoch": 60,
    "warmup_step": 50,
    "warmup_mode": "linear",
    "warmup_ratio": 1/3.0,
    "sgd_step": [8, 11],
    "sgd_momentum": 0.9,

    # train
    "batch_size": 2,
    "loss_scale": 1,
    "momentum": 0.91,
    "weight_decay": 1e-4,
    "epoch_size": 60,
    "save_checkpoint": True,
    "save_checkpoint_epochs": 10,
    "keep_checkpoint_max": 5,
    "save_checkpoint_path": "./",

    #"mindrecord_dir": "../MindRecord_COCO_TRAIN",
    "mindrecord_dir": "/opt/data0/ICDAR",
    "use_coco":, True,
    "coco_root": "/opt/data0/coco/",
    "cocotext_json": "/opt/data0/coco/cocotext.v2.json",
    "train_image0": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/Challenge2_Training_Task12_Images/",
    "train_image1": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/Challenge1_Training_Task12_Images/",
    "train_image2": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/flickr/images",
    "train_txt0": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/Challenge2_Training_Task1_GT/",
    "train_txt1": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/Challenge1_Training_Task1_GT/",
    "train_txt2": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/flickr/word_annotation",
    "text_image": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/Challenge2_Test_Task12_Images/",
    "text_text": "/opt/data0/ICDAR_2013/ICDAR2PASCAL_VOC/ICDAR2013/Challenge2_Test_Task1_GT/",
    "train_data_type": "train2017",
    "val_data_type": "val2017",
    "instance_set": "annotations/instances_{}.json",
    "coco_classes": ('background', 'mock1', 'mock1'),
    "num_classes": 3
})
