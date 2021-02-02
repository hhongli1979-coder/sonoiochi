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
"""Network parameters."""
from easydict import EasyDict

# use for low case number
config1 = EasyDict({
    "img_width": 960,
    "img_height": 576,
    "keep_ratio": False,
    "flip_ratio": 0.0,
    "photo_ratio": 0.0,
    "expand_ratio": 1.0,

    # anchor
    "feature_shapes": (36, 60),
    "anchor_scales": [8],
    "anchor_ratios": [0.5, 1.0, 2.0],
    "anchor_strides": [4, 8, 16, 32, 64],
    "num_anchors": 14,
    "anchor_base": 16,

    # rpn
    "use_fc_rpn": True,
    "rpn_in_channels": 256,
    "rpn_feat_channels": 512,
    "rpn_loss_cls_weight": 1.0,
    "rpn_loss_reg_weight": 3.0,
    "rpn_cls_out_channels": 2,

    # bbox_assign_sampler
    "neg_iou_thr": 0.5,
    "pos_iou_thr": 0.7,
    "min_pos_iou": 0.001,
    "num_bboxes": 30240,
    "num_gts": 256,
    "num_expected_neg": 512,
    "num_expected_pos": 256,

    #proposal
    "activate_num_classes": 2,
    "use_sigmoid_cls": False,

    # train proposal
    "rpn_proposal_nms_across_levels": False,
    "rpn_proposal_nms_pre": 2000,
    "rpn_proposal_nms_post": 1000,
    "rpn_proposal_max_num": 1000,
    "rpn_proposal_nms_thr": 0.7,
    "rpn_proposal_min_bbox_size": 8,

    # rnn structure
    "input_size": 512,
    "num_step": 60,
    "rnn_batch_size":36,
    "hidden_size": 128,

    # LR
    "base_lr": 0.001,
    "decay_epoch": 1,
    "warmup_epoch": 10,
    "warmup_mode": "linear",
    "sgd_step": [8, 11],
    "sgd_momentum": 0.9,
    "base_step": 1764,
    
    # training
    "batch_size": 1,
    "total_epoch": 100,
    "warmup_ratio": 1/3.0,
    "momentum": 0.9,
    "save_checkpoint": True,
    "save_checkpoint_epochs": 2,
    "save_checkpoint_steps": 2298,
    "keep_checkpoint_max": 50,
    "save_checkpoint_path": "./",
    "use_dropout": False,
    "loss_scale": 1,
    "weight_decay": 1e-4,
    
    # test proposal
    "rpn_nms_across_levels": False,
    "rpn_nms_pre": 2000,
    "rpn_nms_post": 1000,
    "rpn_max_num": 1000,
    "rpn_nms_thr": 0.7,
    "rpn_min_bbox_min_size": 8,
    "test_iou_thr": 0.7,
    "test_max_per_img": 100,
    "test_batch_size": 1,
    "use_python_proposal": False,

    # text proposal connection
    "max_horizontal": 60,
    "text_proposals_min_score": 0.7,
    "text_proposals_nms_thresh": 0.2,
    "min_v_overlaps": 0.7,
    "min_size_sim": 0.7,
    "min_ratio": 0.5,
    "line_min_score": 0.9,
    "text_proposals_width": 16,
    "min_num_proposals": 2,

    # dataset
    "coco_root": "/home/yongjie/qjw/workspace/dataset/coco/",
    "coco_train_data_type": "train2017",
    "cocotext_json": "/home/yongjie/qjw/workspace/dataset/coco/cocotext.v2.json",
    "icdar_train_path": "",
    "icdar_test_path": "",
    "flick_train_path": "",
    "pretrain_dataset_path": "/home/yongjie/qjw/workspace/dataset/ctpn_final_dataset/pretrain/",
    "finetune_dataset_path": "",
    "test_dataset_path": "",
    "mindrecord_dir": "/home/yongjie/qjw/workspace/dataset/ctpn_dataset/mindrecord/coco/",
    "pretraining_dataset_file": "/home/yongjie/qjw/workspace/dataset/ctpn_dataset/mindrecord/train/icdar_2013_2015_train.mindrecord0",
    "finetune_dataset_file": "/home/yongjie/qjw/workspace/dataset/ctpn_final_dataset/finetune/ctpn_finetune.mindrecord0"
})

