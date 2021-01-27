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
"""
network config setting, will be used in dataset.py, run_pretrain.py
"""
import math
from easydict import EasyDict as edict
import mindspore.common.dtype as mstype
from src.utils import ModelConfig


cfg = edict({
    # train config
    'per_batch_size': 4,
    'sink_size': 100,
    'epoch_size': 10,
    'gpt_network': '350M',  # "350M", "13B", "175B" or self-defined
    'use_recompute': False,

    # parallel config
    'parallel_mode': "semi_auto_parallel",
    'data_parallel_num': 8,
    'model_parallel_num': 1,
    'gradients_mean': True,
    'full_batch': False,
    'enable_parallel_optimizer': False,
    'grad_accumulation_step': 1,
    'comm_fusion_layers': 10,

    # optimizer config
    'loss_scale_value': 1024,
    'scale_factor': 2,
    'scale_window': 1000,
    'enable_global_norm': False,
    'optimizer': 'AdamWeightDecay',  # "Lamb" or "AdamWeightDecay"
    'start_lr': 5e-5,
    'end_lr': 1e-7,
    'warmup_steps': 1000,
    'weight_decay': 1e-2,
    'decay_steps': 200000,
    'decay_filter': lambda x: 'layernorm' not in x.name.lower() and 'bias' not in x.name.lower(),

    # checkpoint config
    'save_checkpoint_steps': 100,
    'keep_checkpoint_max': 10,
    'integrated_save': True
})


# Recommended configuration for classic model scales
if cfg.gpt_network == '350M':
    gpt_net_cfg = ModelConfig(
        per_batch_size=cfg.per_batch_size,
        data_parallel_num=cfg.data_parallel_num,
        model_parallel_num=cfg.model_parallel_num,
        use_recompute=cfg.use_recompute,
        comm_fusion_layers=cfg.comm_fusion_layers,
        seq_length=1024,
        vocab_size=50272,
        embedding_size=1024,
        num_layers=24,
        num_heads=16,
        expand_ratio=4,
        post_layernorm_residual=False,
        dropout_rate=0.1,
        compute_dtype=mstype.float16,
        use_past=False
    )
elif cfg.gpt_network == '13B':
    cfg.per_batch_size = 2
    cfg.data_parallel_num = 4
    cfg.model_parallel_num = 8
    cfg.full_batch = True
    cfg.use_recompute = True
    cfg.enable_parallel_optimizer = True
    cfg.loss_scale_value = math.pow(2, 32)
    cfg.start_lr = 3e-5
    gpt_net_cfg = ModelConfig(
        per_batch_size=cfg.per_batch_size,
        data_parallel_num=cfg.data_parallel_num,
        model_parallel_num=cfg.model_parallel_num,
        use_recompute=cfg.use_recompute,
        comm_fusion_layers=cfg.comm_fusion_layers,
        seq_length=1024,
        vocab_size=50272,
        embedding_size=5120,
        num_layers=40,
        num_heads=32,
        expand_ratio=4,
        post_layernorm_residual=False,
        dropout_rate=0.1,
        compute_dtype=mstype.float16,
        use_past=False
    )
elif cfg.gpt_network == '175B':
    cfg.per_batch_size = 4
    cfg.data_parallel_num = 4
    cfg.model_parallel_num = 64
    cfg.full_batch = True
    cfg.use_recompute = True
    cfg.enable_parallel_optimizer = True
    cfg.loss_scale_value = math.pow(2, 32)
    cfg.start_lr = 1e-4
    gpt_net_cfg = ModelConfig(
        per_batch_size=cfg.per_batch_size,
        data_parallel_num=cfg.data_parallel_num,
        model_parallel_num=cfg.model_parallel_num,
        use_recompute=cfg.use_recompute,
        comm_fusion_layers=cfg.comm_fusion_layers,
        seq_length=1024,
        vocab_size=50304,
        embedding_size=12288,
        num_layers=96,
        num_heads=128,
        expand_ratio=4,
        post_layernorm_residual=False,
        dropout_rate=0.1,
        compute_dtype=mstype.float16,
        use_past=False
    )
else:
    gpt_net_cfg = ModelConfig(per_batch_size=cfg.per_batch_size,
                              data_parallel_num=cfg.data_parallel_num,
                              model_parallel_num=cfg.model_parallel_num,
                              use_recompute=cfg.use_recompute,
                              comm_fusion_layers=cfg.comm_fusion_layers)

print("=====GPT training config======", cfg)
print("=====GPT net config======", gpt_net_cfg)
