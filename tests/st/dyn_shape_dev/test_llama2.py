# Copyright 2023 Huawei Technologies Co., Ltd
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
import pytest
from collections import OrderedDict
import os
import mindspore as ms
from mindformers.tools.register import MindFormerConfig
from mindformers.core.context import build_context
from mindformers.tools.cloud_adapter import cloud_monitor
from mindformers.tools.logger import logger
from mindformers.mindformer_book import MindFormerBook
from mindformers.tools.register import MindFormerRegister, MindFormerModuleType


SUPPORT_MODEL_NAMES = MindFormerBook().get_model_name_support_list()


@cloud_monitor()
def main(config):
    """main."""
    os.environ['LOCAL_DEFAULT_PATH'] = config.output_dir
    os.environ['GLOG_v'] = '2'
    os.environ['MS_DEV_COMPILE_PRINT'] = '1'
    os.environ['MS_ENABLE_GE'] = '1'
    os.environ['MS_ENABLE_REF_MODE'] = '1'
    # init context
    build_context(config)

    # build context config
    logger.info(".........Build context config..........")

    config.model.model_config.checkpoint_name_or_path = config.load_checkpoint
    trainer = MindFormerRegister.get_instance_from_cfg(config.trainer, MindFormerModuleType.TRAINER)
    trainer.train(config, is_full_config=True)


@pytest.mark.env_onecard
@pytest.mark.platform_arm_ascend_training
def test_llama2():
    """
    Feature: DynamicShape.
    Description: Test llama2 precompile with dynamic shape.
    Expectation: No exception.
    """
    tmp_cfg = {'auto_trans_ckpt': False,
               'auto_tune': False,
               'autotune_per_step': 10,
               'callbacks': [OrderedDict([('type', 'MFLossMonitor')]),
                             OrderedDict([('type', 'CheckpointMointor'),
                                          ('prefix', 'llama_7b'),
                                          ('save_checkpoint_steps', 100),
                                          ('integrated_save', False),
                                          ('async_save', False)]),
                             OrderedDict([('type', 'ObsMonitor')])],
               'context': {'device_id': int(os.getenv('DEVICE_ID')),
                           'device_target': 'Ascend',
                           'enable_graph_kernel': False,
                           'graph_kernel_flags': '--disable_expand_ops=Softmax,Dropout '
                                                 '--enable_parallel_fusion=true '
                                                 '--reduce_fuse_depth=8 '
                                                 '--enable_auto_tensor_inplace=true',
                           'max_call_depth': 10000,
                           'max_device_memory': '10GB',
                           'mode': 0,
                           'save_graphs': True,
                           'save_graphs_path': './ir'},
               'do_eval': False,
               'filepath_prefix': './autotune',
               'init_start_profile': False,
               'layer_decay': 0.65,
               'layer_scale': False,
               'load_checkpoint': '',
               'lr_scale_factor': 256,
               'lr_schedule': {'learning_rate': 0.0003,
                               'lr_end': 3e-05,
                               'total_steps': -1,
                               'type': 'CosineWithWarmUpLR',
                               'warmup_ratio': 0.03},
               'metric': {'type': 'PerplexityMetric'},
               'micro_batch_interleave_num': 1,
               'model': {'arch': {'type': 'LlamaForCausalLM'},
                         'model_config': {'batch_size': 1,
                                          'bos_token_id': 1,
                                          'checkpoint_name_or_path': 'llama2_7b',
                                          'compute_dtype': 'float16',
                                          'compute_in_2d': False,
                                          'do_sample': False,
                                          'eos_token_id': 2,
                                          'extend_method': 'None',
                                          'hidden_size': 4096,
                                          'ignore_token_id': -100,
                                          'layernorm_compute_type': 'float32',
                                          'max_decode_length': 512,
                                          'multiple_of': 256,
                                          'num_heads': 32,
                                          'num_layers': 1,
                                          'offset': 0,
                                          'pad_token_id': 0,
                                          'param_init_type': 'float16',
                                          'pretrain_seqlen': 4096,
                                          'repetition_penalty': 1,
                                          'rms_norm_eps': 1e-05,
                                          'rotary_dtype': 'float16',
                                          'seq_length': 4096,
                                          'softmax_compute_type': 'float16',
                                          'top_k': 3,
                                          'top_p': 1,
                                          'type': 'LlamaConfig',
                                          'use_flash_attention': False,
                                          'use_past': False,
                                          'use_past_shard': False,
                                          'vocab_size': 32000}},
               'only_save_strategy': False,
               'optimizer': {'beta1': 0.9,
                             'beta2': 0.95,
                             'eps': 1e-08,
                             'learning_rate': 0.0003,
                             'type': 'FP32StateAdamWeightDecay'},
               'output_dir': 'llama2_output',
               'parallel': {'enable_alltoall': False,
                            'enable_parallel_optimizer': True,
                            'full_batch': True,
                            'gradients_mean': False,
                            'parallel_mode': 1,
                            'parallel_optimizer_config': {'gradient_accumulation_shard': False,
                                                          'parallel_optimizer_threshold': 64},
                            'search_mode': 'sharding_propagation',
                            'strategy_ckpt_save_file': './ckpt_strategy.ckpt'},
               'parallel_config': {'data_parallel': 2,
                                   'gradient_aggregation_group': 4,
                                   'micro_batch_num': 16,
                                   'model_parallel': 1,
                                   'pipeline_stage': 4,
                                   'use_seq_parallel': False,
                                   'vocab_emb_dp': True},
               'processor': {'return_tensors': 'ms',
                             'tokenizer': {'bos_token': '<s>',
                                           'eos_token': '</s>',
                                           'pad_token': '<unk>',
                                           'type': 'LlamaTokenizer',
                                           'unk_token': '<unk>'},
                             'type': 'LlamaProcessor'},
               'profile': False,
               'profile_communication': False,
               'profile_memory': True,
               'profile_start_step': 1,
               'profile_stop_step': 10,
               'recompute_config': {'mp_comm_recompute': True,
                                    'parallel_optimizer_comm_recompute': False,
                                    'recompute': True,
                                    'recompute_slice_activation': True,
                                    'select_recompute': False},
               'remote_save_url': 'Please input obs url on AICC platform.',
               'resume_training': False,
               'run_mode': 'train',
               'runner_config': {'batch_size': 1,
                                 'epochs': 2,
                                 'sink_mode': False,
                                 'sink_size': 2},
               'runner_wrapper': {'scale_sense': {'loss_scale_value': 4294967296,
                                                  'scale_factor': 2,
                                                  'scale_window': 1000,
                                                  'type': 'DynamicLossScaleUpdateCell'},
                                  'type': 'MFTrainOneStepCell',
                                  'use_clip_grad': True},
               'seed': 0,
               'src_strategy_path_or_dir': '',
               'train_dataset': {'batch_size': 1,
                                 'data_loader': {'dataset_dir': './llama2_data',
                                                 'shuffle': True,
                                                 'type': 'MindDataset'},
                                 'drop_remainder': True,
                                 'input_columns': ['input_ids'],
                                 'num_parallel_workers': 8,
                                 'numa_enable': False,
                                 'prefetch_size': 1,
                                 'python_multiprocessing': False,
                                 'repeat': 1},
               'train_dataset_task': {'dataset_config': {'batch_size': 1,
                                                         'data_loader': {'dataset_dir': './llama2_data',
                                                                         'shuffle': True,
                                                                         'type': 'MindDataset'},
                                                         'drop_remainder': True,
                                                         'input_columns': ['input_ids'],
                                                         'num_parallel_workers': 8,
                                                         'numa_enable': False,
                                                         'prefetch_size': 1,
                                                         'python_multiprocessing': False,
                                                         'repeat': 1},
                                      'type': 'CausalLanguageModelDataset'},
               'trainer': {'model_name': 'llama2_7b',
                           'type': 'CausalLanguageModelingTrainer'},
               'use_parallel': False}

    cfg = MindFormerConfig(**tmp_cfg)
    ms.set_context(precompile_only=True)
    main(cfg)
