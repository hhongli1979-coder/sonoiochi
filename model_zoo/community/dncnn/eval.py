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
"""model evaluation"""
import os
import argparse
import glob
import cv2
import numpy as np

from mindspore import Tensor, ops
import mindspore.common.dtype as mstype
from mindspore.train.serialization import load_param_into_net, load_checkpoint

from src.networks import DnCNN
from src.utils import batch_PSNR_SSIM, batch_imshow

os.environ["CUDA_VISIBLE_DEVICES"] = '2'

parser = argparse.ArgumentParser(description="DnCNN_Test")
parser.add_argument("--num_of_layers", type=int, default=17, help="Number of total layers")
parser.add_argument("--ckpt_path", type=str, default='', help="restore ckpt file path")
parser.add_argument("--test_data_path", type=str, default='./data/Test/Set12',
                    help='test on Set12 or Set68')
parser.add_argument("--test_noiseL", type=float, default=25, help='noise level used on test set')
parser.add_argument("--verbose", type=bool, default=False, help='show image result')
opt = parser.parse_args()


def normalize(data):
    return data/255.


def main():
    # build model
    print('Loading model ...\n')
    net = DnCNN()
    param_dict = load_checkpoint(opt.ckpt_path)
    load_param_into_net(net, param_dict)

    # load data
    print('Loading data ...\n')
    files_source = glob.glob(os.path.join(opt.test_data_path, '*.png'))
    files_source.sort()

    # process data
    psnr_test = 0
    ssim_test = 0
    for f in files_source:
        # img
        img = cv2.imread(f)
        img = normalize(np.float32(img[:, :, 0]))
        img = np.expand_dims(img, 0)
        img = np.expand_dims(img, 1)
        source = Tensor(img, dtype=mstype.float32)
        # noise
        noise = np.random.standard_normal(size=source.shape) * (opt.test_noiseL / 255.0)
        noise = Tensor(noise, dtype=mstype.float32)
        # noisy image
        noisy_img = source + noise
        # predict
        out = ops.clip_by_value(noisy_img-net(noisy_img), 0., 1.)
        # verbose
        if opt.verbose:
            save_path = os.path.join('./', opt.test_data_path.split('/')[-1] + '_L%s_result'%opt.test_noiseL)
            if not os.path.exists(save_path):
                os.mkdir(save_path)
            batch_imshow(source, noisy_img, out, os.path.join(save_path, f.split('/')[-1]))
        psnr, ssim = batch_PSNR_SSIM(out, source, 1.)
        psnr_test += psnr
        ssim_test += ssim
        print('Image id: %s, PSNR: %.2f, SSIM: %.2f'%(f.split('/')[-1], psnr, ssim))
    psnr_test /= len(files_source)
    ssim_test /= len(files_source)
    print("Dataset: %s, noise level: %d, PSNR = %.3f, SSIM = %.3f" %
          (opt.test_data_path.split('/')[-1], opt.test_noiseL, psnr_test, ssim_test))


if __name__ == "__main__":
    main()
