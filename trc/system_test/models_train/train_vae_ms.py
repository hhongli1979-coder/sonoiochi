import os

import numpy as np
from tqdm import tqdm

import mindspore.nn as nn
import mindspore as M
from mindspore import Tensor
import mindspore.dataset as ds
from mindspore import load_param_into_net
from mindspore import dtype as mstype
from mindspore.dataset.transforms import c_transforms
from mindspore import export
from train_utils import saveInOut, saveT, setupGradPrint

from Horizontal_FL.device.cifar_data import BlobsDataset
from Horizontal_FL.device.nets.vae_ms import VAE
from Horizontal_FL.device.nets.vae_ms import VaeLoss
from Horizontal_FL.device.nets.vae_ms import VaeWithLossCell
from Horizontal_FL.device.nets.vae_ms import VaeTrainOneStepCell
from Horizontal_FL.server.utils import load_ms_checkpoint
from Horizontal_FL.server.utils import save_ms_checkpoint
from Horizontal_FL.server.utils import save_loss_plot

from Horizontal_FL.device.model_zoo.client_config import VAE_INPUT_SHAPE
from Horizontal_FL.device.model_zoo.client_config import VAE_LATENT_DIM
from Horizontal_FL.device.model_zoo.client_config import VAE_HIDDEN_DIM
from Horizontal_FL.device.model_zoo.client_config import NUM_CLASS
from Horizontal_FL.device.model_zoo.client_config import CLIENT_EP
from Horizontal_FL.device.model_zoo.client_config import RESUME
from Horizontal_FL.device.model_zoo.client_config import MODEL_SAVE_DIR
from Horizontal_FL.device.model_zoo.client_config import PLOT_DIR


class BatchGenerator:
    def __init__(self, x, yy):
        self.data = x
        self.label = yy
        self.size = len(x)

    # support slice
    def __getitem__(self, index):
        return self.data[index], self.label[index]

    def __len__(self):
        return self.size


def vae_train_epoch(net, train_data, epochs, epoch_begin, batch_size=32):
    """Get train data loader and build dataset from GeneratorDataset"""
    train_dataset = ds.GeneratorDataset(train_data, ["data", "label"],
                                        shuffle=True)
    type_cast_op = c_transforms.TypeCast(mstype.float32)
    train_dataset = train_dataset.map(operations=type_cast_op)

    train_dataset = train_dataset.batch(batch_size)

    # 引入损失函数
    crit = VaeLoss()
    net_with_criterion = VaeWithLossCell(net, crit)

    # 设定优化器
    opt = nn.Adam(params=net.trainable_params(), learning_rate=0.0)

    # 自定义网络训练
    train_net = VaeTrainOneStepCell(net_with_criterion, opt)

    # 设置网络为训练模式
    train_net.set_train()

    print("<============= epoch begin ===================>")
    # 获取训练过程数据
    epoch_loss = []
    #BitExact -- Save network prior to training
    # x= Tensor(np.random.normal(1., 1., (32,2)), M.float32)
    x = Tensor(np.ones([32,2]).astype(np.float32))
    export(train_net, x,  file_name="vae_be_train.mindir", file_format='MINDIR')
    # setupGradPrint(train_net)
    # tmp = net(x)
    # print("before train: \n", tmp)
    print("-------------------------------------------------------------------------------------------------")
    for epoch in range(0,1):#tqdm(range(epoch_begin, epochs + 1)):
        train_loss = 0
        dataset_size = 0
        for item in train_dataset.create_dict_iterator():
            train_x = item["data"]
            dataset_size += len(train_x)
            loss = train_net(train_x)
            train_loss += loss.asnumpy() 
            label = item["label"]
            print("train_x shape:", train_x.shape)
            export(train_net, train_x,  file_name="vae_train.mindir", file_format='MINDIR')  # 添加export语句获取MindIR格式模型文件
            # saveInOut("../train_io/vae" , train_x, label, net_with_criterion, train_net, epoch=1)
            saveT(Tensor(train_x.asnumpy()), "../train_io/vae_input1.bin")
            saveT(Tensor(loss.asnumpy()), "../train_io/vae_output1.bin")
            break


        loss_avg = train_loss / dataset_size
        epoch_loss.append(loss_avg)
        print('epoch {:3d}, avg_loss {:.3f}'.format(epoch, loss_avg))

        # save_ms_checkpoint(net, MODEL_SAVE_DIR, epoch)
	#mindir_name = "vae_train.mindir"
        #export(train_net, train_x, label, file_name=mindir_name, file_format='MINDIR')  # 添加export语句获取MindIR格式模型文件

    """plot loss change"""
    save_loss_plot(epoch_loss, PLOT_DIR)
    # save data for training
    x_tag = net(x)
    # [x, x_recon, z_prior_mean, log_var, y]
    print("x_tag:\n", x_tag)
    saveT(x, "../train_io/vae_be_input1.bin")
    # x86
    # saveT(x_tag[1], "../train_io/vae_be_output1.bin") #256
    # saveT(x_tag[4], "../train_io/vae_be_output2.bin") #256
    # saveT(x_tag[3], "../train_io/vae_be_output3.bin") #2560
    # saveT(x_tag[2], "../train_io/vae_be_output4.bin") #5120
    # saveT(x_tag[2], "../train_io/vae_be_output5.bin") #5120
    # saveT(x_tag[4], "../train_io/vae_be_output6.bin") #256
    # saveT(x_tag[4], "../train_io/vae_be_output7.bin") #256
    
    # arm64 (without random standard normal)
    saveT(x_tag[2], "../train_io/vae_be_output1.bin") #5120  output is tensor Default/network-VaeWithLossCell/_backbone-VAE/Mul-op212 
    saveT(x_tag[1], "../train_io/vae_be_output2.bin") #256  output is tensor Default/network-VaeWithLossCell/_backbone-VAE/gaussian_layer-Gaussian/Sub-op186
    saveT(x_tag[3], "../train_io/vae_be_output3.bin") #2560 output is tensor Default/network-VaeWithLossCell/_backbone-VAE/decoder_input-Dense/BiasAdd-op158
    saveT(x_tag[4], "../train_io/vae_be_output4.bin") #256 output is tensor Default/network-VaeWithLossCell/_backbone-VAE/Add-op217
    saveT(x_tag[2], "../train_io/vae_be_output5.bin") #5120 output is tensor Default/network-VaeWithLossCell/_backbone-VAE/gaussian_layer-Gaussian/Sub-op207
    saveT(x_tag[4], "../train_io/vae_be_output6.bin") #256  output is tensor Default/network-VaeWithLossCell/_backbone-VAE/classifier-SequentialCell/2-Softmax/Softmax-op201
    

if __name__ == "__main__":
    """set numpy random seed """
    np.random.seed(4)

    """get data """
    blobs_dataset = BlobsDataset()
    (x_train, y_train), (x_test, y_test) = blobs_dataset.load_data()
    train_loader = BatchGenerator(x_train, y_train)
    test_loader = BatchGenerator(x_test, y_test)

    """ init network """
    input_shape = VAE_INPUT_SHAPE
    latent_dim = VAE_LATENT_DIM
    hidden_dims = VAE_HIDDEN_DIM
    num_classes = NUM_CLASS
    client_ep = CLIENT_EP

    net_model = VAE(input_shape, latent_dim, num_classes, hidden_dims=hidden_dims)

    if RESUME:
        if os.path.exists(MODEL_SAVE_DIR):
            param_dict, epoch_start = load_ms_checkpoint(net_model,
                                                         MODEL_SAVE_DIR)

            # check epoch_start whether greater than epochs or epoch_start =1 ?
            if epoch_start >= client_ep:
                raise AssertionError("Model had trained finish !")

            epoch_start += 1
            if param_dict is not None:
                param_not_load = load_param_into_net(net_model, param_dict)
                if len(param_not_load) > 0:
                    raise ValueError("No right to load checkpoint to model!")
            else:
                raise ValueError("No right to load checkpoint to model!")

        else:
            info = "No Right Set RESUME value! Please check whether right."
            raise ValueError(info)
    else:
        epoch_start = 1

    """ train data"""
    vae_train_epoch(net_model, train_loader, client_ep, epoch_start)
