import mindspore
import mindspore.common.dtype as mstype
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import Tensor
import numpy as np
# package for testing
from src.model.generator import *
from mindspore import context
from src.dataset.traindataset import create_traindataset
class PSNRLoss(nn.Cell):
    def __init__(self,generator):
        super(PSNRLoss,self).__init__()
        self.generator=generator
        self.pixel_criterion=nn.MSELoss()
    def construct(self,HR_img,LR_img):
        hr=HR_img
        sr=self.generator(LR_img)
        psnr_loss=self.pixel_criterion(hr,sr)
        return psnr_loss


context.set_context(mode=context.PYNATIVE_MODE, device_id=3)
# code for testing
if __name__ == '__main__':
    generator=Generator()
    psnrloss=PSNRLoss(generator)
    ds=create_traindataset(16)
    data_loader=ds.create_dict_iterator()
    for data in data_loader:
        hrimage=data['HR']
        lrimage=data['LR']
        res=psnrloss(hrimage,lrimage)
        print(res)