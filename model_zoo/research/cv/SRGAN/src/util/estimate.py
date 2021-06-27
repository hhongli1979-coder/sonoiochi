import mindspore
import mindspore.nn as nn
import numpy as np
from mindspore import context
import mindspore.ops as ops
from mindspore import Tensor
import mindspore.common.dtype as mstype
#
from wys.sr.dataset.testdataset import create_testdataset
from wys.sr.model.generator import get_generator


def test(model,dataloader):
    mse_loss=nn.MSELoss()
    total_psnr_value=0
    total=7
    log=ops.Log()  
    for data in dataloader:                                                     #!!!!!!!!!!!!!!!!!!!!!!!!!  
        lr_test=data['LR']
        hr_test=data['HR']
        sr_test=model(lr_test)
        total_psnr_value+=10*(log(1/mse_loss(sr_test,hr_test))/log(Tensor(10,mstype.float32)))
    out=total_psnr_value/7
    return out

#code for testing
if __name__ == '__main__':   
    context.set_context(mode=context.PYNATIVE_MODE, device_id=7)
    generator=get_generator(4,0.01)
    ds=create_testdataset(96,4,16)
    dataloader=ds.create_dict_iterator()
    # print("testing")
    # mse_loss=nn.MSELoss()
    # for data in dataloader:                                                     #!!!!!!!!!!!!!!!!!!!!!!!!!  
    #     lr_test=data['LR']
    #     hr_test=data['HR']
    #     sr_test=generator(lr_test)
    #     mse=mse_loss(sr_test,hr_test)
    out=test(generator,dataloader)
    print(out)
    
    