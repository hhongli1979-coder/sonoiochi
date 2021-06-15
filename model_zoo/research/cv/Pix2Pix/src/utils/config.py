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
# ===========================================================================

"""
    Define the common options that are used in both training and test.
"""

import argparse
from mindspore.context import ParallelMode
from mindspore import context
from mindspore.communication.management import init, get_rank

def get_args():
    '''
        get args.
    '''
    parser = argparse.ArgumentParser(description='Pix2Pix Model')

    # parameters
    parser.add_argument('--device_target', type=str, default='Ascend', choices=('Ascend', 'GPU'),
                        help='device where the code will be implemented (default: Ascend)')
    parser.add_argument('--device_num', type=int, default=1, help='device num, default is 1.')
    # parser.add_argument('--device_id', type=int, default=0, help='device id, default is 0.')
    # parser.add_argument('--init_type', type=str, default='normal', choices=('normal', 'xavier'), \
    #                     help='network initialization, default is normal.')
    parser.add_argument('--init_gain', type=float, default=0.02,
                        help='scaling factor for normal, xavier and orthogonal, default is 0.02.')
    parser.add_argument('--image_size', type=int, default=256, help='input image_size, default is 256.')
    parser.add_argument('--batch_size', type=int, default=1, help='batch_size, default is 1.')
    parser.add_argument('--LAMBDA_Dis', type=float, default=0.5, help='weight for Discriminator Loss')
    parser.add_argument('--LAMBDA_GAN', type=int, default=1, help='weight for GAN Loss.')
    parser.add_argument('--LAMBDA_L1', type=int, default=100, help='weight for L1 Loss')
    parser.add_argument('--beta1', type=float, default=0.5, help='Adam beta1, default is 0.5.')
    parser.add_argument('--beta2', type=float, default=0.999, help='Adam beta2, default is 0.999.')
    parser.add_argument('--lr', type=float, default=0.0002, help='learning rate, default is 0.0002.')
    # parser.add_argument('--lr_policy', type=str, default='linear', choices=('linear', 'constant'), \
    #                     help='learning rate policy, default is linear')
    parser.add_argument('--epoch_num', type=int, default=200, help='epoch number for training, default is 200.')

    # The location of input and output data
    # parser.add_argument('--train_data_dir', default='./maps/train/', help='训练时的输入数据')
    parser.add_argument('--train_data_dir', default='./facades/train/', help='训练时的输入数据')
    parser.add_argument('--ckpt_dir', type=str, default='./ckpt_gen', help='ckpt')
    parser.add_argument('--train_fakeimg_dir', type=str, default='./results/', help='训练时每个epoch结束任一图片的训练结果')
    parser.add_argument('--loss_show_dir', default='./loss_show', help='训练时loss的图像')
    # parser.add_argument('--val_data_dir', default='./maps/val/', help='测试时的输入数据')
    parser.add_argument('--val_data_dir', default='./facades/test/', help='测试时的输入数据')
    parser.add_argument('--predict_dir', type=str, default='./predict/', help='模型在验证集上的预测结果')
    args = parser.parse_args()

    if args.device_num > 1:
        context.set_context(mode=context.GRAPH_MODE, device_target=args.platform, save_graphs=args.save_graphs)
        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(parallel_mode=ParallelMode.DATA_PARALLEL, gradients_mean=True,
                                          device_num=args.device_num)
        init()
        args.rank = get_rank()
    else:
        context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
        # context.set_context(mode=context.GRAPH_MODE, device_target=args.platform,
        #                     save_graphs=args.save_graphs, device_id=args.device_id)

        # args.rank = 0
        # args.device_num = 1

    return args
