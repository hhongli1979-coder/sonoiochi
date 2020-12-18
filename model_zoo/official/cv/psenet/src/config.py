<<<<<<< HEAD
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


from easydict import EasyDict as ed

config = ed({
    "INFER_LONG_SIZE": 1920,
    "KERNEL_NUM": 7,
    "INFERENCE": True,  # INFER MODE\TRAIN MODE

    # backbone
    "BACKBONE_LAYER_NUMS": [3, 4, 6, 3],
    "BACKBONE_IN_CHANNELS": [64, 256, 512, 1024],
    "BACKBONE_OUT_CHANNELS": [256, 512, 1024, 2048],

    # neck
    "NECK_OUT_CHANNEL": 256,

    # loss-function
    'LOSS' : 'dice_loss',

    # lr
    #"BASE_LR": 1e-3,
    ##Set BASE_LR to 0.002..  will multiple by number of devices in use
    "BASE_LR": 2e-3,
    "TRAIN_TOTAL_ITER": 58000,
    "WARMUP_STEP": 620,
    "WARMUP_RATIO": 1/3,

    # dataset for train
    "TRAIN_ROOT_DIR": "psenet/ic15/",
    "TRAIN_IMG_DIRS": 'ch4_train',
    "TRAIN_GT_DIRS": 'ch4_train',
    "TRAIN_GT_PREFIX": '',
    ##Examle entray where this woudl need to be true: "img_1000.jpg,100,200, 300, 400, 300,400, 400,400,Textdescription"
    "TRAIN_GT_INC_IMAGE": False,
    "TRAIN_GT_DELIMETER": ',',
    "TRAIN_GT_PREFIX": 'gt_',

    "TRAIN_IS_TRANSFORM": True,
    "TRAIN_LONG_SIZE": 640,
    "TRAIN_MIN_SCALE": 0.5,
    "TRAIN_DATASET_SIZE": 1000,
    "TRAIN_BATCH_SIZE": 4,

    ##RANDOM_SCALE is how much to zoom the image
    "TRAIN_RANDOM_SCALE": '0.5,1,2,3',
    "TRAIN_ROTATE_ANGLE": 10,
    #"TRAIN_ROTATE_ANGLE": 90,
    "TRAIN_PERSPECTIVE_MAG": 0,
    "TRAIN_BUFFER_SIZE": 8,
    "TRAIN_REPEAT_NUM": 100,
    "TRAIN_REPEAT_NUM": 20,
    "TRAIN_DROP_REMAINDER": True,
    "TRAIN_MODEL_SAVE_PATH": "./checkpoints/",

    # dataset for test
    "TEST_IMG_DIR": '',
    "TEST_ROOT_DIR": "psenet/ic15/",
    "TEST_DATASET_SIZE": 500,
    "TEST_BUFFER_SIZE": 4,
    "TEST_DROP_REMAINDER": False,

    # air config
    "air_filename": "psenet_bs_1",
})
=======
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


from easydict import EasyDict as ed

config = ed({
    "INFER_LONG_SIZE": 1920,
    "KERNEL_NUM": 7,
    "INFERENCE": True,  # INFER MODE\TRAIN MODE

    # backbone
    "BACKBONE_LAYER_NUMS": [3, 4, 6, 3],
    "BACKBONE_IN_CHANNELS": [64, 256, 512, 1024],
    "BACKBONE_OUT_CHANNELS": [256, 512, 1024, 2048],

    # neck
    "NECK_OUT_CHANNEL": 256,
 
    # loss-function
    'LOSS' : 'dice_loss',

    # lr
    #"BASE_LR": 1e-3,
    ##Set BASE_LR to 0.002..  will multiple by number of devices in use
    "BASE_LR": 2e-3,
    "TRAIN_TOTAL_ITER": 58000,
    "WARMUP_STEP": 620,
    "WARMUP_RATIO": 1/3,

    # dataset for train
    "TRAIN_ROOT_DIR": "psenet/ic15/",
    "TRAIN_IMG_DIRS": 'ch4_train',
    "TRAIN_GT_DIRS": 'ch4_train',
    "TRAIN_GT_PREFIX": '',
    #need to be true: "img_1000.jpg,10,20,30,10,30,40, 40,40,description"
    "TRAIN_GT_INC_IMAGE": False,
    "TRAIN_GT_DELIMETER": ',',
    "TRAIN_IS_TRANSFORM": True,
    "TRAIN_GT_PREFIX": 'gt_',
    "TRAIN_LONG_SIZE": 640,
    "TRAIN_MIN_SCALE": 0.5,
    
    "TRAIN_DATASET_SIZE": 1000,
    ##RANDOM_SCALE is how much to zoom the image
    "TRAIN_RANDOM_SCALE": '0.5,1,2,3',
    "TRAIN_ROTATE_ANGLE": 10,
    #"TRAIN_ROTATE_ANGLE": 90,
    "TRAIN_PERSPECTIVE_MAG": 0,
    "TRAIN_BUFFER_SIZE": 8,
    "TRAIN_BATCH_SIZE": 4,
    "TRAIN_REPEAT_NUM": 100,
    "TRAIN_REPEAT_NUM": 20,
    "TRAIN_DROP_REMAINDER": True,
    "TRAIN_MODEL_SAVE_PATH": "./checkpoints/",

    # dataset for test
    "TEST_IMG_DIR": '',
    "TEST_ROOT_DIR": "psenet/ic15/",
    "TEST_DATASET_SIZE": 500,
    "TEST_BUFFER_SIZE": 4,
    "TEST_DROP_REMAINDER": False,

    # air config
    "air_filename": "psenet_bs_1",
})
>>>>>>> b7ec7576f... fixing pylint issues
