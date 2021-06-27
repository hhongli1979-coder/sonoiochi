import mindspore.dataset as ds
import mindspore.common.dtype as mstype
import os
import random
import numpy as np
from PIL import Image
from mindspore.dataset.vision import Inter 
import mindspore.dataset.vision.py_transforms as py_vision
from mindspore.dataset.transforms.py_transforms import Compose


#package for testing
from mindspore import context




class mydata:
    def __init__(self, LR_path, GT_path, in_memory = True):
        
        self.LR_path = LR_path
        self.GT_path = GT_path
        self.in_memory = in_memory
  
        
        self.LR_img = sorted(os.listdir(LR_path))
        self.GT_img = sorted(os.listdir(GT_path))
        
        if in_memory:
            self.LR_img = [np.array(Image.open(os.path.join(self.LR_path, LR)).convert("RGB")).astype(np.float32) for LR in self.LR_img]
            self.GT_img = [np.array(Image.open(os.path.join(self.GT_path, HR)).convert("RGB")).astype(np.float32) for HR in self.GT_img]
        
    def __len__(self):
        
        return len(self.LR_img)
        
    def __getitem__(self, i):
        
        img_item = {}
        
        if self.in_memory:
            GT = self.GT_img[i].astype(np.float32)
            LR = self.LR_img[i].astype(np.float32)
            
        else:
            GT = np.array(Image.open(os.path.join(self.GT_path, self.GT_img[i])).convert("RGB"))
            LR = np.array(Image.open(os.path.join(self.LR_path, self.LR_img[i])).convert("RGB"))

        img_item['GT'] = (GT / 127.5) - 1.0
        img_item['LR'] = (LR / 127.5) - 1.0
        img_item['GT'] = img_item['GT'].transpose(2, 0, 1).astype(np.float32)
        img_item['LR'] = img_item['LR'].transpose(2, 0, 1).astype(np.float32)
        
        return  img_item['LR'],img_item['GT']
    
        
    

   

def create_testdataset(batchsize):
    dataset=mydata("/data/Set14/LR","/data/Set14/HR",in_memory = False)
    DS=ds.GeneratorDataset(dataset,column_names=["LR","HR"])
    DS=DS.batch(batchsize)
    return DS


if __name__ == '__main__':   
    context.set_context(mode=context.PYNATIVE_MODE, device_id=0)
    ds=create_testdataset(1)
    data_loader=ds.create_dict_iterator()
    for data in data_loader:
        print(data['LR'].shape)
       
      