import mindspore.nn as nn
from mindspore.common import set_seed
from src.model.generator import *
from src.model.discriminator import *
from src.loss.psnr_loss import PSNRLoss
from src.loss.gan_loss import  DiscriminatorLoss,GeneratorLoss
from src.dataset.traindataset import create_traindataset
from src.dataset.testdataset import create_testdataset
from src.trainonestep.train_psnr import TrainOnestepPSNR
from src.trainonestep.train_gan import *
from mindspore import Model, load_checkpoint, save_checkpoint, load_param_into_net
from src.trainonestep.train_gan import TrainOneStepD,TrainOnestepG
import argparse
from mindspore import context
from PIL import Image
import os
from mindspore import Tensor
import mindspore.common.dtype as mstype
import mindspore.ops as ops
import numpy as np
import time
from skimage.color import rgb2ycbcr
from skimage.metrics import peak_signal_noise_ratio
from mindspore.context import ParallelMode
from mindspore.communication.management import init, get_rank
context.set_context(mode=context.GRAPH_MODE, device_id=0)
set_seed(1)
parser = argparse.ArgumentParser(description="Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network.")
parser.add_argument('--upscale_factor', default=4, type=int, choices=[2, 4, 8],
                    help='super resolution upscale factor')
parser.add_argument("--image_size", type=int, default=96,
                    help="Image size of high resolution image. (default: 96)") 
parser.add_argument("--train_batch_size", default=16, type=int,
                    metavar="N",
                    help="batch size for training")
parser.add_argument("--test_batch_size", default=1, type=int,
                    metavar="N",
                    help="batch size for tesing")                          
parser.add_argument("--gan_epochs", default=1000, type=int, metavar="N",
                    help="Number of total gan epochs to run. (default: 4000)")
parser.add_argument("--start_gan_epoch", default=0, type=int, metavar='N',
                    help="Manual gan epoch number (useful on restarts). (default: 0)")             
parser.add_argument('--init_type', type=str, default='normal', choices=("normal", "xavier"), \
                    help='network initialization, default is normal.')
parser.add_argument('--init_gain', type=float, default=0.02, \
                    help='scaling factor for normal, xavier and orthogonal, default is 0.02.')
parser.add_argument("--scale", type = int, default = 4)
parser.add_argument("--run_distribute", type=int, default=0, help="Run distribute, default: false.")
parser.add_argument("--device_id", type=int, default=0, help="device id, default: 0.")
parser.add_argument("--device_num", type=int, default=1, help="number of device, default: 0.")
parser.add_argument("--rank_id", type=int, default=0, help="Rank id, default: 0.")

if __name__ == '__main__':
    args = parser.parse_args()
    context.set_context(mode=context.GRAPH_MODE, device_id=args.device_id,save_graphs=False)
    #distribute
    if args.run_distribute:
            print("distribute")
            context.set_context(device_id=int(os.getenv("DEVICE_ID")))
            device_num = args.device_num
            context.reset_auto_parallel_context()
            context.set_auto_parallel_context(parallel_mode=ParallelMode.DATA_PARALLEL, gradients_mean=True,
                                              device_num=device_num)
            init()

            rank = get_rank()
    #create dataset
    
    train_ds=create_traindataset(args.train_batch_size)
    test_ds=create_testdataset(args.test_batch_size)
    train_data_loader=train_ds.create_dict_iterator()
    test_data_loader=test_ds.create_dict_iterator()
    args = parser.parse_args()
    
    #defination of network
    generator=get_generator(4,0.02)
    discriminator=get_discriminator(96,0.02)
    params = load_checkpoint("/home/wys/srgan/ckpt/srresnet16/best.ckpt")
    load_param_into_net(generator, params)
    
    # print("fine_tune!")
    # params = load_checkpoint("/home/wys/srgan2/ckpt1/srgan2/D_model_900.ckpt")
    # load_param_into_net(discriminator, params)
    #network with loss
       
    discriminator_loss=DiscriminatorLoss(discriminator,generator)
    generator_loss=GeneratorLoss(discriminator,generator)
    
    #optimizer
   
    # milestone = [args.gan_epochs//2, args.gan_epochs]                                                                   
    # learning_rates = [0.0001, 0.00001]
    # lr=nn.piecewise_constant_lr(milestone, learning_rates)
    generator_optimizer=nn.Adam(generator.trainable_params(),1e-4 )
    discriminator_optimizer=nn.Adam(discriminator.trainable_params(),1e-4)
    
    #operation for testing 
    op = ops.ReduceSum(keep_dims=False)
    #trainonestep
    train_discriminator=TrainOneStepD(discriminator_loss,discriminator_optimizer)
    train_generator = TrainOnestepG(generator_loss,generator_optimizer)   
    k=0
    bestpsnr=0
    weizhi='/home/wys/srgan/ckpt1/srgan4/process'
    print('==============================================start training GAN==============================================')    
    #   trainGAN    
    for epoch in range(args.start_gan_epoch,args.gan_epochs):
        print('training {:d} epoch'.format(epoch+1))
        since = time.time()
        for data in train_data_loader:
            lr=data['LR']
            hr=data['HR']
            D_loss=train_discriminator(hr,lr)
            G_loss=train_generator (hr,lr)
        print("D_loss:")
        print(D_loss.mean())
        print("G_loss:")
        print(G_loss.mean())
        time_elapsed = time.time() - since
        print('needed time:{:.0f}m {:.0f}s'.format(epoch+1,time_elapsed // 60, time_elapsed % 60))
    
        
        print("=======================start valing==========================")
        psnr_list = []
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
            mean=np.mean(psnr_list)
        print("psnr")
        print(mean)
        
        if (epoch+1)%100==0:
            print("===========saving ckpt==============")
            save_checkpoint(train_generator, 'src/ckpt/G_model_%03d.ckpt'%(epoch+1))
            save_checkpoint(train_discriminator, 'src/ckpt/D_model_%03d.ckpt'%(epoch+1))
        with open(weizhi,"a") as f:
            f.write('===epoch=== : %s \n' % (epoch+1))
            f.write('D_loss : %s \n' % D_loss.mean()) 
            f.write('G_loss : %s \n' % G_loss.mean())
            f.write('psnr : %s \n' % mean)   
            f.write('===end===')      
            