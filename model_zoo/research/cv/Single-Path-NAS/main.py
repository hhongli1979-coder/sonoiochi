import os
import argparse
import mindspore
from mindspore import Tensor
import numpy as np
import mindspore.dataset as ds
import mindspore.nn as nn
# from mindspore import context, Model, load_checkpoint, load_param_into_net  # ///
from mindspore import context, Model
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.common.initializer import Normal
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor
import mindspore.dataset.vision.c_transforms as CV
import mindspore.dataset.transforms.c_transforms as C
from mindspore.dataset.vision import Inter
from mindspore.nn.metrics import Accuracy
from mindspore import dtype as mstype
from mindspore.nn.loss import SoftmaxCrossEntropyWithLogits
# from needed_model_ms import *
import models_ms as model
import time


def create_dataset(data_path, if_shuffle=True, batch_size=32, repeat_size=1,
                   num_parallel_workers=1):
    """ create dataset for train or test
    Args:
        data_path: Data path
        if_shuffle: if shuffle
        batch_size: The number of data records in each group
        repeat_size: The number of replicated data records
        num_parallel_workers: The number of parallel workers
    """
    # define dataset
    imagenet_ds = ds.ImageFolderDataset(data_path, num_parallel_workers=num_parallel_workers,
                                        shuffle=if_shuffle, decode=True, extensions=[".jpg", ".jpeg", ".JPEG"])
    # define operation parameters
    resize_height, resize_width = 224, 224
    rescale = 1.0 / 255.0
    shift = 0.0
    rescale_nml = 1 / 0.3081
    shift_nml = -1 * 0.1307 / 0.3081
    # define map operations
    resize_op = CV.Resize((resize_height, resize_width), interpolation=Inter.LINEAR)  # Resize images to (224, 224)
    rescale_nml_op = CV.Rescale(rescale_nml, shift_nml)  # normalize images
    rescale_op = CV.Rescale(rescale, shift)  # rescale images
    hwc2chw_op = CV.HWC2CHW()  # change shape from (height, width, channel) to (channel, height, width) to fit network.
    type_cast_op = C.TypeCast(mstype.int32)  # change data type of label to int32 to fit network
    # apply map operations on images
    imagenet_ds = imagenet_ds.map(operations=type_cast_op, input_columns="label", num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=resize_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=rescale_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=rescale_nml_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=hwc2chw_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    # apply DatasetOps
    imagenet_ds = imagenet_ds.batch(batch_size, drop_remainder=True)
    imagenet_ds = imagenet_ds.repeat(repeat_size)
    return imagenet_ds


def train_net(network_model, epoch_size, data_path, repeat_size, ckpoint_cb, sink_mode):
    """Define the training method."""
    print("============== Starting Training ==============")
    # load training dataset
    ds_train = create_dataset(os.path.join(data_path, "train"), if_shuffle=True, batch_size=32, repeat_size=repeat_size)
    network_model.train(epoch_size, ds_train, callbacks=[ckpoint_cb, LossMonitor()], dataset_sink_mode=sink_mode)


def test_net(network, network_model, data_path):
    """Define the evaluation method."""
    print("============== Starting Testing ==============")
    # load testing dataset
    ds_eval = create_dataset(os.path.join(data_path, "test"), if_shuffle=False)
    file_list = os.listdir('./')
    for filename in file_list:
        de_path = os.path.join('./', filename)
        if de_path.endswith('.ckpt'):
            param_dict = load_checkpoint(de_path)
            # load parameter to the network
            load_param_into_net(network, param_dict)
            acc = network_model.eval(ds_eval, dataset_sink_mode=False)
            print("============== Accuracy:{} ==============".format(acc), de_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MindSpore SPNAS Example')
    parser.add_argument('--device_target', type=str, default="Ascend", choices=['Ascend', 'GPU', 'CPU'],
                        help='device where the code will be implemented (default: CPU)')
    parser.add_argument('--hymenoptera_path', default="/home/huawei/from_pc_pycharm/huawei_model_competition/ResNet50+BAM/ms/output/hymenoptera_data/", help='path to dataset')
    parser.add_argument('--epochs', default=5, type=int, metavar='N', help='number of total epochs to run')
    parser.add_argument('--lr', '--learning-rate', default=0.01, type=float, metavar='LR', help='initial learning rate')
    parser.add_argument('--class_num', '--class-num', default=1000, type=int, help='class number')
    parser.add_argument('--device_id', type=int, default=0, choices=[0, 1, 2, 3, 4, 5, 6, 7],
                        help='device id used (Ascend)')
    args = parser.parse_args()
    context.set_context(mode=context.PYNATIVE_MODE, device_target=args.device_target, device_id=args.device_id)
    # context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target, device_id=args.device_id)
    dataset_sink_mode = not args.device_target == "CPU"
    # learning rate setting
    lr = args.lr
    momentum = 0.9
    dataset_size = 1
    hymenoptera_path = args.hymenoptera_path
    epochs = args.epochs
    # define the loss function
    net_loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    # create the network
    print("************** Loading model **************")
    net = model.SuperMobileNetV2(
        first_conv_param={"in_channels": 3, "out_channels": 32, "kernel_size": 3, "stride": 2},
        middle_conv_params=[
            {"in_channels": 32, "out_channels": 16, "expand_ratio_list": [3, 6], "kernel_size_list": [3, 5],
             "blocks": 1, "stride": 1},
            {"in_channels": 16, "out_channels": 24, "expand_ratio_list": [3, 6], "kernel_size_list": [3, 5],
             "blocks": 2, "stride": 2},
            {"in_channels": 24, "out_channels": 32, "expand_ratio_list": [3, 6], "kernel_size_list": [3, 5],
             "blocks": 3, "stride": 2},
            {"in_channels": 32, "out_channels": 64, "expand_ratio_list": [3, 6], "kernel_size_list": [3, 5],
             "blocks": 4, "stride": 2},
            {"in_channels": 64, "out_channels": 96, "expand_ratio_list": [3, 6], "kernel_size_list": [3, 5],
             "blocks": 3, "stride": 1},
            {"in_channels": 96, "out_channels": 160, "expand_ratio_list": [3, 6], "kernel_size_list": [3, 5],
             "blocks": 3, "stride": 2},
            {"in_channels": 160, "out_channels": 320, "expand_ratio_list": [3, 6], "kernel_size_list": [3, 5],
             "blocks": 1, "stride": 1},
        ],
        last_conv_param={"in_channels": 320, "out_channels": 1280, "kernel_size": 1, "stride": 1},
        drop_prob=0.5,
        num_classes=args.class_num
    )  # ///
    print("************** Load successfully **************")
    input_ = Tensor(np.random.randint(0, 5, [2, 3, 224, 224]), mindspore.float32)
    out = net(input_)
    print(out, out.shape, "=========================================")
    # define the optimizer
    net_opt = nn.Momentum(net.trainable_params(), lr, momentum)
    config_ck = CheckpointConfig(save_checkpoint_steps=int(240 / 32), keep_checkpoint_max=5)  # ///
    # save the network model and parameters for subsequence fine-tuning
    ckpoint = ModelCheckpoint(prefix="checkpoint_bam", config=config_ck)
    # group layers into an object with training and evaluation features
    model = Model(net, net_loss, net_opt, metrics={"Accuracy": Accuracy()})

    time1 = time.time()
    train_net(model, epochs, hymenoptera_path, dataset_size, ckpoint, dataset_sink_mode)
    time2 = time.time()
    test_net(net, model, hymenoptera_path)
    print(time2 - time1)
