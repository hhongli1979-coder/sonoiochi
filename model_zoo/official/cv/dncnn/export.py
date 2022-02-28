# #!/usr/bin/env python3
# # encoding: utf-8
# # @Time    : 2021/3/17
# # @Author  : chen yiqiang
# # @Contact : yiqiang.chen@yahoo.fr
# # @File    : export.py

import argparse
import numpy as np

import mindspore as ms
from mindspore import Tensor, load_checkpoint, load_param_into_net, export, context

from src.model import DnCNN

parser = argparse.ArgumentParser(description='DnCNN')
parser.add_argument("--batch_size", type=int, default=1, help="batch size")
parser.add_argument("--image_height", type=int, default=256, help="image_height")
parser.add_argument("--image_width", type=int, default=256, help="image_width")
parser.add_argument("--ckpt_file", type=str, required=True, help="Checkpoint file path.")
parser.add_argument("--file_name", type=str, default="DnCNN", help="output file name.")
parser.add_argument('--file_format', type=str, choices=["AIR", "ONNX", "MINDIR"], default='MINDIR', help='file format')
parser.add_argument('--model_type', type=str, default='DnCNN-S', choices=['DnCNN-S', 'DnCNN-B', 'DnCNN-3'], help='type of DnCNN')

args = parser.parse_args()


if __name__ == '__main__':
    context.set_context(mode=context.GRAPH_MODE, device_target="GPU")
    if args.model_type == 'DnCNN-S':
        network = DnCNN(1, num_of_layers=17)
    elif args.model_type == 'DnCNN-3' or args.model_type == 'DnCNN-B':
        network = DnCNN(1, num_of_layers=20)
    else:
        print("wrong model type")
        exit()

    param_dict = load_checkpoint(args.ckpt_file)
    load_param_into_net(network, param_dict)

    input_arr = Tensor(np.ones([args.batch_size, 1, args.image_height, args.image_width]), ms.float32)
    export(network, input_arr, file_name=args.file_name, file_format=args.file_format)