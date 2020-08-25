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
eval.
"""
import os
import sys
from mindspore import context
from mindspore import nn
from mindspore.train.model import Model
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.common import dtype as mstype
from src.dataset import create_dataset
from src.config import set_config
from src.args import eval_parse_args
from src.utils import set_context, switch_precision
from src.mobilenetV2 import mobilenet_v2



if __name__ == '__main__':

    os.system("export DEVICE_ID=0;export RANK_ID=0;export RANK_SIZE=1")
    if os.path.exists("./eval"):
        os.system("rm -rf ./eval;mkdir eval")

    args_opt = eval_parse_args()
    config = set_config(args_opt)
    set_context(args_opt, config)
    net = mobilenet_v2(num_classes=args_opt.num_classes, platform=args_opt.platform)

    loss = nn.SoftmaxCrossEntropyWithLogits(
        is_grad=False, sparse=True, reduction='mean')

    if args_opt.platform == "Ascend":
        switch_precision(net, mstype.float16)

    dataset = create_dataset(args = args_opt, do_train=False, repeat_num=1)

    step_size = dataset.get_dataset_size()

    assert args_opt.checkpoint_path
    param_dict = load_checkpoint(args_opt.checkpoint_path)
    load_param_into_net(net, param_dict)

    net.set_train(False)

    model = Model(net, loss_fn=loss, metrics={'acc'})
    res = model.eval(dataset)
    print("result:", res, "ckpt=", args_opt.checkpoint_path)
