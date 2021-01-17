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
network config setting, will be used in train.py
"""
__all__ = ['ModelConfig', 'TrainConfig']

class ModelConfig:
    """Configs for model"""
    
    def __init__(self, vocab_size, batch_size, seq_length, embed_table='normal'):
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.num_classes = 5
        self.wordvec_length = 300
        self.rnn_hidden_size = 300
        self.text_hidden_size = 400
        self.drop_out = 0.5
        self.embed_table = embed_table
        self.num_layers = 1

class TrainConfig:
    """Configs for training"""
    
    def __init__(self):
        self.batch_size = 64
        self.seq_length = 55
        self.epoch_size = 3
        self.lr_normal = 1.2e-3
        self.weight_decay = 0
        self.warmup_range = 0 / 20
        self.normalrun_range = 13 / 20
        self.shrink1_range = 0 / 20
        self.shrink2_range = 7 / 20
        self.keep_checkpoint_max = 4
        self.data_path = "./data/SST/"
        self.glove_path = "./data/glove.42B/glove.42B.300d.txt"
        self.device_target = 'GPU'


