# Copyright 2020 Huawei Technologies Co., Ltd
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
"""Lenet Tutorial
The sample can be run on CPU, GPU and Ascend 910 AI processor.
"""
import os
import argparse
import mindspore.dataset as ds
import mindspore.nn as nn
# from mindspore import context, Model, load_checkpoint, load_param_into_net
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
import resnet_mindspore_model as resnet_model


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
    # imagenet_ds = ds.ImageFolderDataset(data_path, num_parallel_workers=num_parallel_workers,
    #                                     shuffle=if_shuffle, decode=True, extensions=[".jpg", ".jpeg", ".JPEG"])
    imagenet_ds = ds.ImageFolderDataset(data_path, num_parallel_workers=num_parallel_workers,
                                        shuffle=if_shuffle, decode=True)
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
    imagenet_ds = imagenet_ds.map(operations=type_cast_op, input_columns="label",
                                  num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=resize_op, input_columns="image",
                                  num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=rescale_op, input_columns="image",
                                  num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=rescale_nml_op, input_columns="image",
                                  num_parallel_workers=num_parallel_workers)
    imagenet_ds = imagenet_ds.map(operations=hwc2chw_op, input_columns="image",
                                  num_parallel_workers=num_parallel_workers)
    # apply DatasetOps
    imagenet_ds = imagenet_ds.batch(batch_size, drop_remainder=True)
    imagenet_ds = imagenet_ds.repeat(repeat_size)
    return imagenet_ds


def train_net(network_model, epoch_size, data_path, repeat_size, ckpoint_cb, sink_mode):
    """Define the training method."""
    print("============== Starting Training ==============")
    # load training dataset. <mindspore.dataset.engine.datasets.BatchDataset object at 0xffff8c0d1b10>
    ds_train = create_dataset(os.path.join(data_path, "train"), True, 16, repeat_size)
    network_model.train(epoch_size, ds_train, callbacks=[ckpoint_cb, LossMonitor()], dataset_sink_mode=sink_mode)


def test_net(network, network_model, data_path):
    """Define the evaluation method."""
    print("============== Starting Testing ==============")
    # load the saved model for evaluation
    param_dict = load_checkpoint("checkpoint_resnet50-5_15.ckpt")
    # load parameter to the network
    load_param_into_net(network, param_dict)
    # load testing dataset
    ds_eval = create_dataset(os.path.join(data_path, "val"))
    acc = network_model.eval(ds_eval, dataset_sink_mode=False)
    print("============== Accuracy:{} ==============".format(acc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MindSpore ResNet Example')
    parser.add_argument('--device_target', type=str, default="CPU", choices=['Ascend', 'GPU', 'CPU'],
                        help='device where the code will be implemented (default: CPU)')
    args = parser.parse_args()
    # context.set_context(mode=context.PYNATIVE_MODE, device_target=args.device_target)
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
    dataset_sink_mode = not args.device_target == "CPU"
    # learning rate setting
    lr = 0.01
    momentum = 0.9
    dataset_size = 1
    mnist_path = r"D:\program_Q\new\data\hymenoptera_data"
    # define the loss function
    net_loss = SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    train_epoch = 5
    # create the network
    print("************** Loading model **************")
    net = resnet_model.resnet50(2)
    print("************** Load successfully **************")
    # define the optimizer
    net_opt = nn.Momentum(net.trainable_params(), lr, momentum)
    config_ck = CheckpointConfig(save_checkpoint_steps=int(245 / 16), keep_checkpoint_max=3)
    # save the network model and parameters for subsequence fine-tuning
    ckpoint = ModelCheckpoint(prefix="checkpoint_resnet50", config=config_ck)
    # group layers into an object with training and evaluation features
    model = Model(net, net_loss, net_opt, metrics={"Accuracy": Accuracy()})

    train_net(model, train_epoch, mnist_path, dataset_size, ckpoint, dataset_sink_mode)
    test_net(net, model, mnist_path)
