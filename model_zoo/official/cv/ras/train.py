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

from src.model import Bone_Model
import mindspore.ops as ops
import mindspore as ms
import mindspore.nn as nn
from mindspore import ParameterTuple
from mindspore.nn import TrainOneStepCell,TrainOneStepWithLossScaleCell
from src.TrainOneStepMyself import TrainOneStep
from src.loss import Loss_fn,BuildTrainNetwork
import numpy as np
#from data import get_loader
from mindspore import Model
from src.dataset_train import TrainDataLoader,get_data_dirlist
from mindspore import save_checkpoint
from mindspore import load_checkpoint,load_param_into_net
import os 
import argparse
from mindspore.communication import init 
from mindspore.context import ParallelMode

parser = argparse.ArgumentParser()
parser.add_argument('--is_modelarts',type=str,default="NO")
parser.add_argument('--distribution_flag',type=str,default='YES',help='distirbution or not')
parser.add_argument('--device_target',type=str,default='Ascend',help="device's name, Ascend,GPU,CPU")
parser.add_argument('--device_id',type=int,default=5,help="Number of device")
parser.add_argument('--lr',type=float,default=5e-5,help="learning rate")
parser.add_argument('--batchsize',type=int,default=10,help="training batch size")
parser.add_argument('--decay_epoch',type=list,default=[70],help='every n epochs dacay learning rate')
parser.add_argument('--epoch',type=int,default=80,help='epoch number')
parser.add_argument('--print_flag',type=int,default=20,help='determines whether to print loss')
parser.add_argument('--data_url',type=str)
parser.add_argument('--pretrained_model',type=str)
parser.add_argument('--train_url',type=str)
par = parser.parse_args()

class RAS_Whole:
    def __init__(self,images_path,labels_path,pre_trained_model_path):
        self.images_path = images_path
        self.labels_path = labels_path
        self.batchsize = par.batchsize
        self.df = par.distribution_flag
        self.pre_trained_model_path = pre_trained_model_path

    def count_params_number(self,model):
        count = 0
        for item in model.trainable_params():
            shape = item.data.shape
            size = np.prod(shape)
            count += size
        return count

    def train(self):
        traindataloader = TrainDataLoader(self.images_path, self.labels_path, batch_size=self.batchsize, df=self.df)

        '''
            model construction
        '''
        model = Bone_Model(device_target, self.pre_trained_model_path)
        param_number = self.count_params_number(model)
        print("The number of the model parameters:{}".format(param_number))
        print("Data Number {}".format(traindataloader.data_number))
        loss_fn = Loss_fn()
        train_model = BuildTrainNetwork(model, loss_fn)
        lr = par.lr
        opt = nn.Adam(params=model.trainable_params(), learning_rate=lr, eps=8e-5)
        train_net = TrainOneStep(train_model, optimizer=opt)
        train_net.set_train()
        total_step = traindataloader.data_number

        '''
            Training 
        '''
        for epoch in range(par.epoch):
            print("-----------------This Training is epoch %d --------------" % (epoch + 1))
            i = 1
            if epoch in par.decay_epoch:
                lr = lr * 0.1
                opt = nn.Adam(params=model.trainable_params(), learning_rate=lr, eps=8e-5)
                train_net = TrainOneStep(train_model, optimizer=opt)
                train_net.set_train()

            for data in traindataloader.dataset.create_dict_iterator():
                image, label = data["data"], data["label"]
                loss = train_net(image, label, par.batchsize)

                if par.distribution_flag is "NO":
                    if (epoch>10) and (loss>0.5):
                        print("Please try once again")
                        return

                if i % par.print_flag == 0 or i == total_step:
                    print("epoch:{:4d}, learning_rate:{:.10f},iter [{:5d}/{:5d}],Loss    ||             ".format(
                        (epoch + 1), lr, i, total_step), end='')
                    print(loss)
                    print("+++++++++++++++++++++++++++++++++++++++++++++++++")

                i += 1

            if par.distribution_flag is "YES":
                if (epoch + 1) % 10 == 0 and ((epoch + 1) > (par.epoch - 30)):
                    if par.is_modelarts is "YES":
                        save_path_all = checkpoint_out + "RAS%d.ckpt" % (epoch + 1)
                    else:
                        save_path_all = save_path + "RAS%d.ckpt" % (epoch + 1)
                    save_checkpoint(train_net, save_path_all)
            else:
                if (epoch + 1) % 5 == 0:
                    if par.is_modelarts is "YES":
                        save_path_all = checkpoint_out + "RAS%d.ckpt" % (epoch + 1)
                    else:
                        save_path_all = save_path + "RAS%d.ckpt" % (epoch + 1)
                    save_checkpoint(train_net, save_path_all)

        if par.is_modelarts is "YES":
            mox.file.copy_parallel(src_url=checkpoint_out, dst_url=models_path)

if __name__ == "__main__":
    device_target = par.device_target
    if par.distribution_flag is 'YES':
        ms.set_seed(1000)
        print("++++++++++++++++++++   Training with distributed style  +++++++++++++++++++")
        device_id = int(os.getenv('DEVICE_ID'))
        device_num = int(os.getenv('RANK_SIZE'))
        ms.context.set_context(mode=ms.context.GRAPH_MODE, device_target=device_target, device_id=device_id)
        ms.context.set_auto_parallel_context(parallel_mode=ParallelMode.DATA_PARALLEL, gradients_mean=True,device_num=device_num)
        init()
    else:
        device_id = int(os.getenv('DEVICE_ID'))
        ms.context.set_context(mode=ms.context.GRAPH_MODE,device_target=device_target,device_id=device_id)

    '''
        dataset loading
    '''
    if par.is_modelarts is "YES":
        data_true_path = par.data_url
        pre_trained_true_path = par.pretrained_model
        models_path = par.train_url
        import moxing as mox

        checkpoint_out = '/cache/train_output/'
        local_data_path = '/cache/train/'
        os.system("mkdir {0}".format(checkpoint_out))
        os.system("rm -rf {0}".format(local_data_path))
        os.system("mkdir {0}".format(local_data_path))
        image_name = 'images.zip'
        label_name = 'labels.zip'
        mox.file.copy_parallel(src_url=data_true_path, dst_url=local_data_path)
        mox.file.copy_parallel(src_url=pre_trained_true_path, dst_url=local_data_path)
        zip_command1 = "unzip -o -q %s -d %s" % (local_data_path + image_name, local_data_path)
        zip_command2 = "unzip -o -q %s -d %s" % (local_data_path + label_name, local_data_path)
        os.system(zip_command1)
        os.system(zip_command2)
        print("unzip success!")

        images_path = local_data_path + "images/"
        labels_path = local_data_path + "labels/"
        pre_trained_model_path = local_data_path + "resnet50.ckpt"
    else:
        images_path = par.data_url + "images/"
        labels_path = par.data_url + "labels"
        pre_trained_model_path = par.pretrained_model + 'resnet50.ckpt'
        save_models_path = par.train_url
        save_path = save_models_path
        if not os.path.exists(save_path):
            os.makedirs(save_path)

    model = RAS_Whole(images_path,labels_path,pre_trained_model_path)
    model.train()



