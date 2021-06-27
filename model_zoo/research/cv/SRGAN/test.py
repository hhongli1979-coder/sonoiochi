import mindspore.nn as nn
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.common import set_seed
from src.model.generator import *
from src.dataset.testdataset import create_testdataset
import argparse
from mindspore import context
from PIL import Image
import os
from mindspore import Tensor
import mindspore.common.dtype as mstype
import mindspore.ops as ops
import numpy as np
import time
import pandas as pd
from skimage.color import rgb2ycbcr
from skimage.metrics import peak_signal_noise_ratio
from src.model.generator import *
#
# from wys.sr.dataset.testdataset import create_testdataset
# from wys.sr.model.generator import get_generator

set_seed(1)
parser = argparse.ArgumentParser(description="Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network.")

parser.add_argument("--batch_size", default=16, type=int,
                    metavar="N",
                    help="Mini-batch size (default: 16), this is the total "
                         "batch size of all GPUs on the current node when "
                         "using Data Parallel or Distributed Data Parallel")                         
parser.add_argument("--psnr_epochs", default=20000, type=int, metavar="N",
                    help="Number of total psnr epochs to run. (default: 20000)")
parser.add_argument("--start_psnr_epoch", default=0, type=int, metavar='N',
                    help="Manual psnr epoch number (useful on restarts). (default: 0)")
parser.add_argument("--gan_epochs", default=4000, type=int, metavar="N",
                    help="Number of total gan epochs to run. (default: 4000)")
parser.add_argument("--start_gan_epoch", default=0, type=int, metavar='N',
                    help="Manual gan epoch number (useful on restarts). (default: 0)")             
parser.add_argument('--init_gain', type=float, default=0.01, \
                    help='scaling factor for normal, xavier and orthogonal, default is 0.02.')
parser.add_argument("--LR_path", type = str, default = '../dataSet/DIV2K/DIV2K_train_LR_bicubic/X4')
parser.add_argument("--GT_path", type = str, default = '../dataSet/DIV2K/DIV2K_train_HR/')
parser.add_argument("--res_num", type = int, default = 16)
parser.add_argument("--num_workers", type = int, default = 0)

parser.add_argument("--L2_coeff", type = float, default = 1.0)
parser.add_argument("--adv_coeff", type = float, default = 1e-3)
parser.add_argument("--tv_loss_coeff", type = float, default = 0.0)
parser.add_argument("--pre_train_epoch", type = int, default = 8000)
parser.add_argument("--fine_train_epoch", type = int, default = 4000)
parser.add_argument("--scale", type = int, default = 4)
parser.add_argument("--patch_size", type = int, default = 24)
parser.add_argument("--feat_layer", type = str, default = 'relu5_4')
parser.add_argument("--vgg_rescale_coeff", type = float, default = 0.006)

parser.add_argument("--generator_path", type = str)
parser.add_argument("--mode", type = str, default = 'train')
parser.add_argument("--device_id", type=int, default=0, help="device id, default: 0.")
context.set_context(mode=context.GRAPH_MODE, device_id=args.device_id,save_graphs=False)
i=0
if __name__ == '__main__':  
    args = parser.parse_args() 
    test_ds=create_testdataset(1)
    test_data_loader=test_ds.create_dict_iterator()
    generator=Generator(4)
    params = load_checkpoint("/home/wys/srgan/scripts/srgan0/src/ckpt/G_model_1000.ckpt")
    load_param_into_net(generator, params)
    op = ops.ReduceSum(keep_dims=False)
    weizhi='/home/wys/srgan/result/Set5/psnr.txt'
    psnr_list = []
    
    print("=======starting test=====")
    for data in test_data_loader:
        lr=data['LR']
        gt=data['HR']
        
        bs, c, h, w = lr.shape[:4]
        gt=gt[:, :, : h * args.scale, : w *args.scale]
            
        output = generator(lr)
        output = op(output,0)
        output =  output.asnumpy()
        output = np.clip(output, -1.0, 1.0)
        gt = op(gt,0)

        output = (output + 1.0) / 2.0
        gt = (gt + 1.0) / 2.0

        output = output.transpose(1,2,0)
        gt=gt.asnumpy()
        gt = gt.transpose(1,2,0)

        y_output = rgb2ycbcr(output)[args.scale:-args.scale, args.scale:-args.scale, :1]
        y_gt = rgb2ycbcr(gt)[args.scale:-args.scale, args.scale:-args.scale, :1]
                
        psnr = peak_signal_noise_ratio(y_output / 255.0, y_gt / 255.0, data_range = 1.0)
        psnr_list.append(psnr)
        psnr=str(psnr)
        print(psnr_list)
        
        with open(weizhi,"w") as f:
            f.write('psnr : %s \n' % psnr)
     

        result = Image.fromarray((output * 255.0).astype(np.uint8))
        result.save('/home/wys/srgan/result/Set5/res_%04d.png'%i)  
        i=i+1
        mean=np.mean(psnr_list)
        mean=str(mean)
        print(mean)
    with open(weizhi,"w") as f:
        f.write('avg psnr : %s \n' % mean)
        
