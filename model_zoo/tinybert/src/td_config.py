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

"""config script for task distill"""

from easydict import EasyDict as edict

phase1_cfg = edict({
    'device_target': 'Ascend',
    'distribute': False,
    'epoch_size': 5,
    'device_id': 7,
    'device_num': 1,
    'num_labels': 2,
    'do_shuffle': "true",
    'enable_data_sink': "true",
    'data_sink_steps': 1,
    'save_checkpoint_path': '',
    'load_teacher_checkpoint_path': '',
    'load_student_checkpoint_path': '',
    'data_dir': '',
    'schema_dir': '',
    'optimizer_cfg': edict({
        'loss_scale_value': 2 ** 16,
        'scale_factor': 2,
        'scale_window': 1000,
        'optimizer': 'AdamWeightDecayDynamicLR',
        'AdamWeightDecayDynamicLR': edict({
            'learning_rate': 5e-5,
            'end_learning_rate': 1e-8,
            'power': 1.0,
            'weight_decay': 1e-4,
            'eps': 1e-6,
        }),
    }),
})

phase2_cfg = edict({
    'device_target': 'Ascend',
    'distribute': False,
    'epoch_size': 5,
    'device_id': 7,
    'device_num': 1,
    'num_labels': 2,
    'do_shuffle': "true",
    'enable_data_sink': "true",
    'data_sink_steps': 1,
    'save_checkpoint_path': '',
    'load_teacher_checkpoint_path': '',
    'data_dir': '',
    'eval_data_dir': '',
    'schema_dir': '',
    'optimizer_cfg': edict({
        'loss_scale_value': 2 ** 16,
        'scale_factor': 2,
        'scale_window': 1000,
        'optimizer': 'AdamWeightDecayDynamicLR',
        'AdamWeightDecayDynamicLR': edict({
            'learning_rate': 2e-5,
            'end_learning_rate': 1e-8,
            'power': 1.0,
            'weight_decay': 1e-4,
            'eps': 1e-6,
        }),
    }),
})
