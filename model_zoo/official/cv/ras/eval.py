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




import sys
sys.path.append("../") 

import mindspore as ms
import numpy as np
import mindspore.dataset.vision.c_transforms as C
import mindspore.ops as ops
import mindspore.nn as nn
import cv2
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--is_modelarts',type=str,default="NO")
parser.add_argument('--device_target',type=str,default="Ascend",help="Ascend,GPU,CPU")
parser.add_argument('--device_id',type=int,default=5,help='Number of device')
parser.add_argument('--cp_number',type=int,help='Number of Checkpoint')
parser.add_argument('--data_url',type=str)
parser.add_argument('--train_url',type=str)
parser.add_argument('--model_path',type=str)
parser.add_argument('--pre_model',type=str)

par = parser.parse_args()

from src.model import Bone_Model
from mindspore import load_checkpoint,load_param_into_net
from src.dataset_test import TrainDataLoader

device_target = par.device_target
device_id = int(os.getenv("DEVICE_ID"))
model_number = int(par.cp_number)
ms.context.set_context(device_target=device_target,device_id=device_id)

if __name__ == "__main__":
    if par.is_modelarts is "YES":
        data_true_path = par.data_url
        pre_model_true_path = par.pre_model
        result_path = par.train_url
        model_true_path = par.model_path
        import moxing as mox

        test_out = '/cache/test_output/'
        local_data_path = '/cache/test/'
        os.system("mkdir {0}".format(test_out))
        os.system("mkdir {0}".format(local_data_path))
        image_name = "images.zip"
        mox.file.copy_parallel(src_url=data_true_path, dst_url=local_data_path)
        mox.file.copy_parallel(src_url=pre_model_true_path, dst_url=local_data_path)
        mox.file.copy_parallel(src_url=model_true_path, dst_url=local_data_path)
        zip_command = "unzip -o -q %s -d %s" % (local_data_path + image_name, local_data_path)
        os.system(zip_command)
        print("unzip success")

        filename = local_data_path + "images/"
        pre_model_path = local_data_path + 'resnet50.ckpt'
        trained_model_path = local_data_path + "RAS%d.ckpt" % model_number
    else:
        filename = par.data_url + 'images/'
        pre_model_path = par.pre_model + 'resnet50.ckpt'
        trained_model_path = par.model_path + "RAS%d.ckpt"%model_number
        save_path = par.train_url
        if not os.path.exists(save_path):
            os.makedirs(save_path)

    testdataloader = TrainDataLoader(filename)

    model = Bone_Model(device_target,pre_model_path)
    param_dict = load_checkpoint(trained_model_path)
    load_param_into_net(model,param_dict)

    Names = []
    for file in os.listdir(filename):
        name = file.split('.')[0] 
        Names.append(name)
    Names = sorted(Names)
    i = 0
    sigmoid = ops.Sigmoid()
    for data in testdataloader.dataset.create_dict_iterator():
        data,data_org = data["data"],data["data_org"]
        img,_,_,_,_ = model(data)
        upsample = ops.ResizeBilinear((data_org.shape[1], data_org.shape[2]),align_corners=False)
        img = upsample(img)
        img = sigmoid(img)
        img = img.asnumpy().squeeze() 
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img = img * 255
        data_name = Names[i]
        if par.is_modelarts is "NO":
            save_path_end = save_path + data_name + '.png'
        else:
            save_path_end = test_out + data_name + '.png'
        cv2.imwrite(save_path_end,img)
        print("---------------  %d OK ----------------"%i)
        i += 1
    print("-------------- EVALUATION END --------------------")
    if par.is_modelarts is "YES":
        mox.file.copy_parallel(src_url=test_out,dst_url=result_path)
    
