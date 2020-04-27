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

"""
config settings, will be used in finetune.py
"""

from easydict import EasyDict as edict
import mindspore.common.dtype as mstype
from mindspore.model_zoo.Bert_NEZHA import BertConfig

cfg = edict({
    # please selete a task type, candidates are NER, XNLI, LCQMC, SENTI
    'task': 'NER',
    'num_labels': 11,     #NER: 11, XNLI: 3, LCQMC: 2, SENTI: 2 
    # please add your own evaluation dataset path here.
    'data_file': '/your/path/train.tfrecord',
    # please add your own data schema json file path here.
    'schema_file': '/your/path/schema.json',
    'epoch_num': 3,
    # please give a prefix of checkpoint to be saved after finetuning.
    'ckpt_prefix': 'bert',
    'ckpt_dir': None,
    # please add the path of your own checkpoint to be loaded into finetune network
    'pre_training_ckpt': '/your/path/pre_training.ckpt',
    'use_crf': True,
    # please choose an optimizer, candidates are AdamWeightDecayDynamicLR, Lamb, Momentum
    'optimizer': 'AdamWeightDecayDynamicLR',
    # AdamWeightDecayDynamicLR optimizer config
    'AdamWeightDecayDynamicLR': edict({
        'decay_steps': 12276*3,
        'learning_rate': 1e-5,
        'end_learning_rate': 0.0,
        'power': 5.0,
        'warmup_steps': 2100,
        'weight_decay'=1e-5,
        'eps'=1e-6,
    }),
    # Lamb optimizer config
    'Lamb': edict({
        'decay_steps': 12276*3,
        'start_learning_rate': 1e-5,
        'end_learning_rate': 0.0,
        'power': 5.0,
        'warmup_steps': 2100,
        'decay_filter': lambda x: False,
    }),
    # Momentum optimizer config
    'Momentum': edict({
        'learning_rate': 2e-5,
        'momentum': 0.9,
    }),
})

if cfg.task in ["XNLI", "LCQMC"]:
    sequence_length = 128
else:
    sequence_length = 256
bert_net_cfg = BertConfig(
    batch_size=16,
    seq_length=sequence_length,
    vocab_size=21136,
    hidden_size=768,
    num_hidden_layers=12,
    num_attention_heads=12,
    intermediate_size=3072,
    hidden_act="gelu",
    hidden_dropout_prob=0.0,
    attention_probs_dropout_prob=0.0,
    max_position_embeddings=512,
    type_vocab_size=2,
    initializer_range=0.02,
    use_relative_positions=False,
    input_mask_from_dataset=True,
    token_type_ids_from_dataset=True,
    dtype=mstype.float32,
    compute_type=mstype.float16,
)
