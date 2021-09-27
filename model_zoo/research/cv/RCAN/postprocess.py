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
"""post process for 310 inference"""
import os
import math
import numpy as np
import cv2 as cv
from mindspore import Tensor
from src.model_utils.config import config
from src.args import args

batch_size = 1

def quantize(img, rgb_range):
    """quantize image range to 0-255"""
    pixel_range = 255 / rgb_range
    img = np.multiply(img, pixel_range)
    img = np.clip(img, 0, 255)
    img = np.round(img) / pixel_range
    return img

def calc_psnr(sr, hr, scale, rgb_range):
    """calculate psnr"""
    hr = np.float32(hr)
    sr = np.float32(sr)
    mse  = np.mean((sr - hr)**2) 
    if hr.size == 1:
        return 0
    
    return 10 * math.log10(255.0 ** 2 /mse)

def calc_ssim(img1, img2, scale):
    """calculate ssim"""
    def ssim(img1, img2):
        """calculate ssim"""
        C1 = (0.01 * 255) ** 2
        C2 = (0.03 * 255) ** 2

        img1 = img1.astype(np.float64)
        img2 = img2.astype(np.float64)
        kernel = cv.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())

        mu1 = cv.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
        mu2 = cv.filter2D(img2, -1, window)[5:-5, 5:-5]
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = cv.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
        sigma12 = cv.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                                (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean()

    border = scale
    img1_y = np.dot(img1, [65.738, 129.057, 25.064]) / 256.0 + 16.0
    img2_y = np.dot(img2, [65.738, 129.057, 25.064]) / 256.0 + 16.0
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    h, w = img1.shape[:2]
    img1_y = img1_y[border:h - border, border:w - border]
    img2_y = img2_y[border:h - border, border:w - border]

    if img1_y.ndim == 2:
        return ssim(img1_y, img2_y)
    if img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for _ in range(3):
                ssims.append(ssim(img1, img2))

            return np.array(ssims).mean()
        if img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))

    raise ValueError('Wrong input image dimensions.')

def get_result(result_path, img_path):
    files = os.listdir(img_path)
    index = 0
    psnr_mean = 0
    ssim_mean = 0
    for file in files:
        file_name = file.split('.')[0]
        output = np.fromfile(os.path.join(result_path, file_name + 'x2_0.bin'), dtype=np.float32)
        labelout = cv.imread(os.path.join('/home/lbc/Set5/HR/',file_name + '.png'))
        output = output.reshape(-1,256,512,3)
        labelout = cv.resize(labelout,(256,512))
        labelout = np.array(labelout)
        labelout = np.float32(labelout)
        labelout = labelout.reshape(-1,256,512,3)
        pred_np = output
        pred_np = quantize(pred_np, 255)
        psnr = calc_psnr(pred_np, labelout, 2, 255.0)
        pred_np = pred_np.reshape(pred_np.shape[-3:]).transpose(1, 0, 2)
        labelout= labelout.reshape(labelout.shape[-3:]).transpose(1, 0, 2)
        ssim = calc_ssim(pred_np, labelout, 2)
        print("current psnr: ", psnr)
        print("current ssim: ", ssim)
        index += 1
        psnr_mean += psnr
        ssim_mean += ssim
    print('Mean psnr of x%s is %.4f' % (2, psnr_mean / index))
    print('Mean ssim of x%s is %.4f' % (2, ssim_mean / index))
if __name__ == '__main__':
    get_result(config.result_path, config.img_path)
