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
from mindspore.train.model import Model
from mindspore.common import dtype as mstype

from src.dataset import create_dataset
from src.config import set_config
from src.mobilenetV2 import MobileNetV2, MobileNetV2Backbone, MobileNetV2Head, mobilenet_v2
from src.args import eval_parse_args
from src.models import load_ckpt
from src.utils import switch_precision, set_context

if __name__ == '__main__':
    args_opt = eval_parse_args()
    config = set_config(args_opt)

    #load the trained checkpoint file to the net for evaluation
    if args_opt.platform == "CPU":
        feature_net = MobileNetV2Backbone(platform=args_opt.platform)
        head_net = MobileNetV2Head(input_channel=feature_net.out_channel, num_classes=config.num_classes)
        load_ckpt(feature_net, args_opt.backbone_ckpt)
        load_ckpt(head_net, args_opt.head_ckpt)
        net = mobilenet_v2(feature_net, head_net)

    else:
        net = MobileNetV2(args_opt.platform, config.num_classes)
        load_ckpt(net, args_opt.pretrain_ckpt)

    set_context(config)

    if args_opt.device_target == "Ascend":
        switch_precision(net, mstype.float16)

    dataset = create_dataset(dataset_path=args_opt.dataset_path, do_train=False, config=config)
    step_size = dataset.get_dataset_size()
    net.set_train(False)

    # loss = nn.SoftmaxCrossEntropyWithLogits(
    #     is_grad=False, sparse=True, reduction='mean')
    # model = Model(net, loss_fn=loss, metrics={'acc'})

    model = Model(net, metrics={'acc'})
    res = model.eval(dataset)
    print("result:", res, "ckpt=", args_opt.checkpoint_path)
