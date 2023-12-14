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
"""
MSLLMEngin interface
"""
import os
import threading
from enum import Enum
from typing import Union, List, Tuple, Dict
from mindspore_lite._checkparam import check_isinstance
from mindspore_lite.tensor import Tensor
from mindspore_lite.lib._c_lite_wrapper import LLMModelConfig_, KVCacheConfig_, MSLLMEngine_

__all__ = ['LLMModelConfig', 'KVCacheConfig', 'MSLLMEngine']

class KVCacheConfig:
    """
    MSLLMEngine Cache Config.
    """
    def __init__(self, max_size: int, block_size: int, swap_space: int):
        self.config_ = KVCacheConfig_()
        self.config_.max_size = max_size
        self.config_.block_size = block_size
        self.config_.swap_space = swap_space

    @property
    def max_size(self):
        """Get max_size of this inference task"""
        return self.config_.max_size

    @max_size.setter
    def max_size(self, max_size):
        """Set max_size of this inference task"""
        self.config_.max_size = max_size

    @property
    def block_size(self):
        """Get block_size of this inference task"""
        return self.config_.block_size

    @block_size.setter
    def block_size(self, block_size):
        """Set block_size of this inference task"""
        self.config_.block_size = block_size

    @property
    def swap_space(self):
        """Get swap_space of this inference task"""
        return self.config_.swap_space

    @swap_space.setter
    def swap_space(self, swap_space):
        """Set swap_space of this inference task"""
        self.config_.swap_space = swap_space


class LLMModelConfig:
    """
    MSLLMEngine config.
    """
    def __init__(self, prefill_model_paths=None, prefill_context=None,
                 prefill_config_file=None, prefill_model_options=None,
                 decoder_model_paths=None, decoder_context=None,
                 decoder_config_file=None, decoder_model_options=None, tokenizer_path=None):
        self.config_ = LLMModelConfig_()
        self.config_.prefill_model_paths = prefill_model_paths
        self.config_.prefill_context = prefill_context
        self.config_.prefill_config_file = prefill_config_file
        self.config_.prefill_model_options = prefill_model_options
        self.config_.decoder_model_paths = decoder_model_paths
        self.config_.decoder_context = decoder_context
        self.config_.decoder_config_file = decoder_config_file
        self.config_.decoder_model_options = decoder_model_options
        self.config_.tokenizer_path = tokenizer_path

    @property
    def prefill_model_paths(self):
        """Get prefill_model_paths of this inference task"""
        return self.config_.prefill_model_paths

    @prefill_model_paths.setter
    def prefill_model_paths(self, prefill_model_paths):
        """Set prefill_model_paths of this inference task"""
        self.config_.prefill_model_paths = prefill_model_paths

    @property
    def prefill_context(self):
        """Get prefill_context of this inference task"""
        return self.config_.prefill_context

    @prefill_context.setter
    def prefill_context(self, prefill_context):
        """Set prefill_context of this inference task"""
        self.config_.prefill_context = prefill_context

    @property
    def prefill_config_file(self):
        """Get prefill_config_file of this inference task"""
        return self.config_.prefill_config_file

    @prefill_config_file.setter
    def prefill_config_file(self, prefill_config_file):
        """Set prefill_config_file of this inference task"""
        self.config_.prefill_config_file = prefill_config_file

    @property
    def prefill_model_options(self):
        """Get prefill_model_options of this inference task"""
        return self.config_.prefill_model_options

    @prefill_model_options.setter
    def prefill_model_options(self, prefill_model_options):
        """Set prefill_model_options of this inference task"""
        self.config_.prefill_model_options = prefill_model_options

    @property
    def decoder_model_paths(self):
        """Get decoder_model_paths of this inference task"""
        return self.config_.decoder_model_paths

    @decoder_model_paths.setter
    def decoder_model_paths(self, decoder_model_paths):
        """Set decoder_model_paths of this inference task"""
        self.config_.decoder_model_paths = decoder_model_paths

    @property
    def decoder_context(self):
        """Get decoder_context of this inference task"""
        return self.config_.decoder_context

    @decoder_context.setter
    def decoder_context(self, decoder_context):
        """Set decoder_context of this inference task"""
        self.config_.decoder_context = decoder_context

    @property
    def decoder_config_file(self):
        """Get decoder_config_file of this inference task"""
        return self.config_.decoder_config_file

    @decoder_config_file.setter
    def decoder_config_file(self, decoder_config_file):
        """Set decoder_config_file of this inference task"""
        self.config_.decoder_config_file = decoder_config_file

    @property
    def decoder_model_options(self):
        """Get decoder_model_options of this inference task"""
        return self.config_.decoder_model_options

    @decoder_model_options.setter
    def decoder_model_options(self, decoder_model_options):
        """Set decoder_model_options of this inference task"""
        self.config_.decoder_model_options = decoder_model_options

    @property
    def tokenizer_path(self):
        """Get tokenizer_path of this inference task"""
        return self.config_.tokenizer_path

    @tokenizer_path.setter
    def tokenizer_path(self, tokenizer_path):
        """Set tokenizer_path of this inference task"""
        self.config_.prefill_model_paths = tokenizer_path


class MSLLMEngine:
    """
    The `MSLLMEngine` class defines a MindSpore's LLMEngine, used to load and manage Large Language Mode,
    and schedule and execute inference request.
    """
    def __init__(self, cluster_id):
        self.role_
        self.engine_ = None
        self.cluster_id_ = cluster_id

    def init(self, model_config: LLMModelConfig, kvcache_config: KVCacheConfig, options: Dict[str, str]):
        """
        Init MSLLMEngine.
        """
        self.engine_ = MSLLMEngine_()
        ret = self.engine_.init_(model_config, kvcache_config, self.cluster_id_, options)
        if not ret.IsOk():
            raise RuntimeError(f"Failed to init MSLLMEngine.")

    def prefill(self, inputs):
        """
        Compelete prefill request
        """
        if not self.engine_:
            raise RuntimeError(f"MSLLMEngine is not inited or init failed, failed in prefill.")
        return self.engine_.prefill_(inputs)

    def decoder(self, inputs):
        """
        Complete decoder request.
        """
        if not self.engine_:
            raise RuntimeError(f"MSLLMEngine is not inited or init failed, failed in decoder.")
        return self.engine_.decoder_(inputs)

