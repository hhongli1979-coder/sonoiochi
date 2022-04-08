""" example code for SWAG training on VGG16 """
import numpy as np
import random

import mindspore.nn as nn
import mindspore as ms
from mindspore import context
from mindspore.nn import WithLossCell, TrainOneStepCell
import mindspore.ops as ops
from utils import get_device_id, get_device_num, get_rank_id, nll, vgg_create_dataset, train, eval, eval_swag, save_checkpoint
from vgg import VGG
import mindspore.nn.probability.zhusuan as zs

op_argmax = ops.Argmax(axis=1)

seed = 1

device = 'CPU'

rank = get_rank_id()
device_id = get_device_id()
group_size = get_device_num()

data_dir = "cifar10"
image_size = (32, 32)
batch_size = 32
num_classes = 10

lr_init = 0.05
swa_lr = 0.01

swa_start = 161
swa_c_epochs = 1

swag_N = 30

momentum = 0.9
weight_decay = 5e-4
epochs = 300
scale = 0.5
max_num_models = 20

save_freq = 300
ckpt_dir = "ckpt"

log_path = "log/log_test"

verbose = True

def lr_schedule():
    lr = []
    for epoch in range(epochs):
        t = (epoch) / float(swa_start)
        lr_ratio = swa_lr / lr_init
        if t <= 0.5:
            factor = 1.0
        elif t <= 0.9:
            factor = 1.0 - (1.0 - lr_ratio) * (t - 0.5) / 0.4
        else:
            factor = lr_ratio
        lr.append(lr_init * factor)
    return lr

def main():
    context.set_context(mode=context.GRAPH_MODE, device_target=device, device_id=device_id)
    ms.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    dataset = vgg_create_dataset(data_dir, batch_size)
    
    # create two same networks, equalize their parameters, and wrap one with SWAG
    network = VGG(num_classes)
    network_swag = VGG(num_classes)
    for param, param_swag in zip(network.get_parameters(), network_swag.get_parameters()):
        param_swag.set_data(param)
    network_swag = zs.SWAG(network_swag, max_num_models)

    lr =lr_schedule()
    optimizer = nn.SGD(network.trainable_params(), learning_rate=lr_init, momentum=momentum, weight_decay=weight_decay)

    # the losses here are different since in SWAG we need to use averaged outputs after sampling, but they perform the same caculation actually
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    loss_swag = nll

    net_with_loss = WithLossCell(network, loss)
    net_train = TrainOneStepCell(net_with_loss, optimizer)
    net_train.set_train()

    train_dataset, test_dataset = dataset.split([0.9, 0.1], randomize=False)
    
    train_iterator = train_dataset.create_tuple_iterator()
    test_iterator = test_dataset.create_tuple_iterator()

    print("====== begin training ======")
    for epoch in range(epochs):
        optimizer.get_lr().set_data(lr[epoch])

        net_train.set_train(True)
        train_loss, train_acc = train(net_train, train_iterator, verbose, log_path)
        net_train.set_train(False)

        valid_loss, valid_acc = eval(net_with_loss, test_iterator, verbose, log_path)

        if (epoch + 1) % save_freq == 0:
            save_checkpoint(net_train, ckpt_dir, epoch + 1, "model")
            if epoch + 1 >= swa_start:
                save_checkpoint(network_swag, ckpt_dir, epoch + 1, "swag_model")

        if epoch + 1 >= swa_start and (epoch + 1 - swa_start) % swa_c_epochs == 0:
            network_swag.collect_model(net_with_loss)
            swag_loss, swag_acc = eval_swag(network_swag, loss_swag, test_iterator, train_iterator, swag_N, verbose, log_path, batch_size, num_classes)
            print("\nepoch: {}/{}, lr: {}\n\ttrain_loss: {}, train_acc: {}\n\tvalid_loss: {}, valid_acc: {}\n\tswag_loss: {}, swag_acc: {}\n".format(epoch+1, epochs, lr[epoch], train_loss, train_acc, valid_loss, valid_acc, swag_loss, swag_acc, flush=True))
            with open(log_path, 'a') as f:
                print("\nepoch: {}/{}, lr: {}\n\ttrain_loss: {}, train_acc: {}\n\tvalid_loss: {}, valid_acc: {}\n\tswag_loss: {}, swag_acc: {}\n".format(epoch+1, epochs, lr[epoch], train_loss, train_acc, valid_loss, valid_acc, swag_loss, swag_acc, flush=True), file=f)
        else:
            print("\nepoch: {}/{}, lr: {}\n\ttrain_loss: {}, train_acc: {}\n\tvalid_loss: {}, valid_acc: {}\n".format(epoch+1, epochs, lr[epoch], train_loss, train_acc, valid_loss, valid_acc, flush=True))
            with open(log_path, 'a') as f:
                print("\nepoch: {}/{}, lr: {}\n\ttrain_loss: {}, train_acc: {}\n\tvalid_loss: {}, valid_acc: {}\n".format(epoch+1, epochs, lr[epoch], train_loss, train_acc, valid_loss, valid_acc, flush=True), file=f)

if __name__ == '__main__':
    main()