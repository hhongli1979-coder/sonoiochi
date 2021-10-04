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
"""export checkpoint file into air models"""
import argparse
import os

import numpy as np

from mindspore import Tensor, context, load_checkpoint, export

from src.gcn import GCN
from src.config import ConfigGCN

parser = argparse.ArgumentParser(description="GCN export")
parser.add_argument("--device_id", type=int, default=0, help="Device id")
parser.add_argument("--ckpt_dir", type=str, default = "./results/model", help="Checkpoint file path.")
parser.add_argument("--dataset", type=str, default="cora", choices=["cora", "citeseer"], help="Dataset.")
parser.add_argument("--file_dir", type=str, default="./results/model", help="output file name.")
parser.add_argument("--file_format", type=str, choices=["AIR", "ONNX", "MINDIR"], default="ONNX", help="file format")
parser.add_argument("--device_target", type=str, default="Ascend",
                    choices=["Ascend", "GPU", "CPU"], help="device target (default: Ascend)")
args = parser.parse_args()

context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
if args.device_target == "Ascend":
    context.set_context(device_id=args.device_id)

if __name__ == "__main__":
    config = ConfigGCN()

    if args.dataset == "cora":
        input_dim = 1433
        class_num = 7
        node_nums = 2708
        adj = Tensor(np.zeros((1, node_nums*node_nums), np.float32))
        feature = Tensor(np.zeros((1, node_nums*input_dim), np.float32))
    else:
        input_dim = 3703
        class_num = 6
        node_nums = 3312
        adj = Tensor(np.zeros((1, node_nums*node_nums), np.float32))
        feature = Tensor(np.zeros((1, node_nums*input_dim), np.float32))

    gcn_net = GCN(config, input_dim, class_num, node_nums)
    gcn_net.set_train(False)
    load_checkpoint(os.path.join(args.ckpt_dir, args.dataset + ".ckpt"), net=gcn_net)
    gcn_net.add_flags_recursive(fp16=True)
    export(gcn_net, adj, feature, file_name=os.path.join(args.file_dir, args.dataset), file_format=args.file_format)
