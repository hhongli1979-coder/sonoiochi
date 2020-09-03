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
from mindspore.train.serialization import load_checkpoint, load_param_into_net

def load_ckpt(network, pretrain_ckpt_path=None, ckpt_usage=None):
    """
    incremental_learning or not
    """
    if ckpt_usage not in ("incremental_learn", "fine_tune"):
        raise ValueError("Unsupported ckpt_usage. Only receive \"fine_tune\" or \"incremental_learn\"")
    param_dict = load_checkpoint(pretrain_ckpt_path)

    if ckpt_usage == "incremental_learn":
        param_dict.pop('head.1.weight')
        param_dict.pop('head.1.bias')
        param_dict.pop('moments.head.1.weight')
        param_dict.pop('moments.head.1.bias')
        load_param_into_net(network, param_dict)
        for param in network.get_parameters():
            if param.name not in ("head.1.weight", "head.1.bias"):
                param.requires_grad = False

    elif ckpt_usage == "fine_tune":
        load_param_into_net(network, param_dict)
