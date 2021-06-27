import mindspore
from mindspore import Tensor
import mindspore.common.dtype as mstype
import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np
import mindspore.common.dtype as mstype
from src.vgg19.define import vgg19
from src.loss.Meanshift import *
# package for testing

from src.dataset.traindataset import create_traindataset
from mindspore import context
from src.loss.Meanshift import *
class DiscriminatorLoss(nn.Cell):
    
    def __init__(self,discriminator,generator):
        super(DiscriminatorLoss,self).__init__()
        self.discriminator=discriminator
        self.generator=generator
        self.adversarial_criterion=nn.BCELoss()
        ones = ops.Ones()
        zeros = ops.Zeros()
        # self.real_lable=Tensor(np.ones([16,3,96,96]), mstype.float32)
        # self.fake_lable=Tensor(np.zeros([16,3,96,96]), mstype.float32)
        self.real_lable=ones((16,1), mstype.float32)
        self.fake_lable=zeros((16,1), mstype.float32)
        
        
    def construct(self,HR_img,LR_img):
        hr=HR_img
        lr=LR_img
        # Generating fake high resolution images from real low resolution images.
        sr=self.generator(lr)
        # Let the discriminator realize that the sample is real.
        real_output=self.discriminator(hr)
        d_loss_real=self.adversarial_criterion(real_output,self.real_lable)
        # Let the discriminator realize that the sample is false.
        fake_output=self.discriminator(sr)
        d_loss_fake=self.adversarial_criterion(fake_output,self.fake_lable)
        d_loss=d_loss_fake+d_loss_real
        return  d_loss


class GeneratorLoss(nn.Cell):
    
    def __init__(self,discriminator,generator):
        super(GeneratorLoss,self).__init__()   
        self.discriminator=discriminator
        self.generator=generator
        self.mse_loss=nn.MSELoss()
        self.adversarial_criterion=nn.BCELoss()
        ones = ops.Ones()
        self.real_lable=ones((16,1), mstype.float32)
        # self.real_lable=Tensor(np.ones([16,1]), mstype.float32)
        self.meanshif=MeanShift()
        self.vgg=vgg19()
        for p in self.meanshif.get_parameters():
            p.requires_grad=False
    def construct(self,HR_img,LR_img):
        #L2loss
        hr=HR_img
        lr=LR_img
        sr=self.generator(lr)
        L2_loss=self.mse_loss(sr,hr)
        
        #adversarialloss
        fake_output=self.discriminator(sr)
        adversarial_loss=self.adversarial_criterion(fake_output,self.real_lable)
        
        #vggloss
        hr=(hr+1.0)/2.0
        sr=(sr+1.0)/2.0
        hr=self.meanshif(hr)
        sr=self.meanshif(sr)
        hr_feat=self.vgg(hr)
        sr_feat=self.vgg(sr)
        percep_loss=self.mse_loss(hr_feat,sr_feat)

        g_loss=0.006*percep_loss+1e-3*adversarial_loss+L2_loss
        return  g_loss
    
 
# code for testing   
context.set_context(mode=context.PYNATIVE_MODE, device_id=0)
if __name__ == '__main__':
    generator=get_generator(4,0.02)
    discriminator=get_discriminator(96,0.02)
    D_loss=DiscriminatorLoss(discriminator,generator)
    G_loss=GeneratorLoss(discriminator,generator)
    ds=create_traindataset(16)
    data_loader=ds.create_dict_iterator()
    for data in data_loader:
        # real_output=discriminator(hrimage)
        # print(real_output.shape)
        hrimage=data['HR']
        lrimage=data['LR']
        res=D_loss(hrimage,lrimage)
        print(res)