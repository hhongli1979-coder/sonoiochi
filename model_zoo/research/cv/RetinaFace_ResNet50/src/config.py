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
"""Config for train and eval."""
file_num = 0  # ////
device_id = 0  # ////
ckpt_num = 54  # ////
cfg_res50 = {
    'device_target': "Ascend",
    'device_id': device_id,
    'variance': [0.1, 0.2],
    'clip': False,
    'loc_weight': 2.0,
    'class_weight': 1.0,
    'landm_weight': 1.0,
    'batch_size': 8,
    'num_workers': 16,
    'num_anchor': 29126,
    'nnpu': 8,  # ////
    'image_size': 840,
    'match_thresh': 0.35,

    # opt
    'optim': 'sgd',  # 'sgd'. 'momentum'
    'momentum': 0.9,
    'weight_decay': 1e-4,
    'loss_scale': 1,  # 1, 1024 will make loss 40+

    # seed
    'seed': 1,

    # lr
    'epoch': 60,
    'T_max': 50,  # cosine_annealing
    'eta_min': 0.0,  # cosine_annealing
    'decay1': 20,
    'decay2': 40,
    'lr_type': 'dynamic_lr',  # 'dynamic_lr', cosine_annealing
    'initial_lr': 0.04,
    'warmup_epoch': -1,  # dynamic_lr: -1, cosine_annealing:0
    'gamma': 0.1,

    # checkpoint
    'ckpt_path': './checkpoint/',
    'keep_checkpoint_max': 8,
    'resume_net': None,

    # dataset
    'training_dataset': './data/widerface/train/label.txt',
    'pretrain': True,
    'pretrain_path': './data/resnet-90_625.ckpt',

    # val
    'val_model': './train_parallel{}/checkpoint/ckpt_{}/RetinaFace-{}_201.ckpt'.format(file_num, file_num, ckpt_num),
    'val_dataset_folder': './data/widerface/val/',
    'val_origin_size': False,
    'val_confidence_threshold': 0.02,
    'val_nms_threshold': 0.4,
    'val_iou_threshold': 0.5,
    'val_save_result': False,
    'val_predict_save_folder': './widerface_result',
    'val_gt_dir': './data/ground_truth/',
    
    # infer
    'infer_dataset_folder': '/home/dataset/widerface/val/',
    'infer_gt_dir': '/home/dataset/widerface/ground_truth/',
}
