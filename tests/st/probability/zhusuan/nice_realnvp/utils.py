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
""" Utils """

import os
import gzip
import urllib.request
from PIL import Image

import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.c_transforms as CV
from mindspore.dataset.vision import Inter

import mindspore
import mindspore.numpy as np
from mindspore import Tensor
from mindspore.common import dtype as mstype

from mindspore.ops import composite
from mindspore.ops import operations as P

from mindspore import nn
from mindspore.nn.probability.zhusuan.framework import BayesianNet



def create_dataset(data_path, batch_size=64, repeat_size=1,
                   num_parallel_workers=1):
    """ create dataset for train or test
    Args:
        data_path: Data path
        batch_size: The number of data records in each group
        repeat_size: The number of replicated data records
        num_parallel_workers: The number of parallel workers
    """
    # define dataset
    mnist_ds = ds.MnistDataset(data_path)

    # define operation parameters
    resize_height, resize_width = 32, 32
    rescale = 1.0 / 255.0
    shift = 0.0

    # define map operations
    # resize images to (32, 32)
    resize_op = CV.Resize((resize_height, resize_width),
                          interpolation=Inter.LINEAR)
    rescale_op = CV.Rescale(rescale, shift)  # rescale images
    # change shape from (height, width, channel) to (channel, height, width) to fit network.
    hwc2chw_op = CV.HWC2CHW()
    # change data type of label to int32 to fit network
    type_cast_op = C.TypeCast(mstype.int32)

    # apply map operations on images
    mnist_ds = mnist_ds.map(input_columns="label", operations=type_cast_op,
                            num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(input_columns="image", operations=resize_op,
                            num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(input_columns="image", operations=rescale_op,
                            num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(input_columns="image", operations=hwc2chw_op,
                            num_parallel_workers=num_parallel_workers)

    # apply DatasetOps
    buffer_size = 10000
    # 10000 as in LeNet train script
    mnist_ds = mnist_ds.shuffle(buffer_size=buffer_size)
    mnist_ds = mnist_ds.batch(batch_size, drop_remainder=True)
    mnist_ds = mnist_ds.repeat(repeat_size)

    return mnist_ds


def check_dir(path):
    """ create document's path """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def save_img(data, name, size=32, num=32):
    """
    Visualize data and save to target files
    Args:
        data: nparray of size (num, size, size)
        name: output file name
        size: image size
        num: number of images
    """
    col = int(num / 8)
    row = 8
    pad = 2

    imgs = Image.new('L', ((size + pad) * col, (size + pad) * row))

    # visualize the image
    data = (data * 255)
    if not isinstance(data, Tensor):
        pass
    else:
        data = np.clip(data, xmin=0, xmax=255)
    k = 0
    for y in range(row):
        for x in range(col):
            if k >= num:
                break
            pic = data[k]
            pic = np.reshape(pic, (size, size))
            pic = pic.astype(np.uint8).asnumpy()
            im = Image.fromarray(pic, 'L')
            imgs.paste(im, ((size + pad) * x, (size + pad) * y))
            k = k + 1
    imgs.save(name)


def unzip_gz(file_name):
    """
    Unzip utils
    """
    f_name = file_name.replace(".gz", "")
    g_file = gzip.GzipFile(file_name)
    open(f_name, "wb+").write(g_file.read())
    g_file.close()


def download_mnist():
    """
    Download mnist if not exists
    """

    url_base = 'https://storage.googleapis.com/cvdf-datasets/mnist/'

    key_file = {
        'train_img': ('train-images-idx3-ubyte.gz', 'train/'),
        'train_label': ('train-labels-idx1-ubyte.gz', 'train/'),
        'test_img': ('t10k-images-idx3-ubyte.gz', 'test/'),
        'test_label': ('t10k-labels-idx1-ubyte.gz', 'test/'),
    }

    os.makedirs("data/MNIST/train", exist_ok=True)
    os.makedirs("data/MNIST/test", exist_ok=True)

    for v in key_file.values():
        file_path = "data/MNIST/" + v[1] + v[0]
        urllib.request.urlretrieve(url_base + v[0], file_path)
        unzip_gz(file_path)
        os.remove(file_path)


class MyWithLossCell(nn.Cell):
    """ the WithLossCell used in training """
    def __init__(self, backbone):
        super().__init__(auto_prefix=False)
        self.backbone = backbone

    def construct(self, data, label):
        _ = label
        return self.backbone(data)

    def backbone_network(self):
        return self.backbone


class MyTrainStep(nn.TrainOneStepCell):
    """ the TrainStep used in training """
    def __init__(self, network, optimizer):
        super().__init__(network, optimizer)
        self.grad = mindspore.ops.GradOperation(get_by_list=True)

    def construct(self, data, label):
        weights = self.weights
        loss = self.network(data, label)
        grads = self.grad(self.network, weights)(data, label)

        return loss, self.optimizer(grads)

class TransformedDistributionSample(nn.Cell):
    """ Sample in the transformed distribution """
    def __init__(self, bijector, distribution):
        super().__init__()
        self.bijector = bijector
        self.distribution = distribution

    def construct(self, shape):
        org_sample = self.distribution("sample", shape)
        return self.bijector("forward", org_sample)


class TransformedDistributionProb(nn.Cell):
    """ Probability of the transformed distribution """
    def __init__(self, bijector, distribution):
        super().__init__()
        self.bijector = bijector
        self.distribution = distribution

    def construct(self, value):
        inverse_value = self.bijector("inverse", value)
        unadjust_prob = self.distribution("log_prob", inverse_value)
        log_jacobian = self.bijector("inverse_log_jacobian", value)
        return unadjust_prob + log_jacobian


class FlowBayesNet(BayesianNet):
    """
    A Bayeisian Network models a generative process for certain varaiables: p(x,z|y) or p(z|x,y) or p(x|z,y)

    Each network in Zhusuan is a BayesianNet, which consists of a set of 'stochastic nodes'.
    Since the current mindspore version does not support storage in __init__(), the nodes
    must be set as input in related functions.

    Supported Platforms:
        ``GPU``
    """

    def __init__(self):
        super().__init__()

        self.fill = P.Fill()
        self.reduce_sum = P.ReduceSum(keep_dims=True)
        self.reduce_mean = P.ReduceMean(keep_dims=True)
        self.support_non_tensor_inputs = True
        self.equal_base = P.Equal()
        self.select_base = P.Select()

    def clip_small(self, x):
        """ clip the small value around zero """
        x_pos = composite.clip_by_value(x, 0, 10000)
        x_neg = composite.clip_by_value(x, -10000, 0)
        x_pos = composite.clip_by_value(x_pos, 1e-6, 10000)
        x_neg = composite.clip_by_value(x_neg, -10000, -1e-6)
        x = x_pos + x_neg
        return x

    def Transformed(self, name, transformed_latent_sample, transformed_latent_prob,
                    sample_num, observed, nodes, reduce_sum=None, reduce_mean=None):
        """
        Transformed distribution wrapped stochastic node.

        Args:
            name (str): The name of stochastic node.
            transformed_latent_sample (TransformedDistributionSample): Class uses for sample,
                defined in TransformedDistributionSample
            transformed_latent_prob (TransformedDistributionProb): Class uses for calculate probability.
            sample_num (tuple): The shape of the sample.
            observed (Dict<str,Tensor>): The data sample, observation. When the keys of observation
                contains the name, the stochastic node will return the observation instead of sampling.
            nodes (Dict<str, <Tensor, Tensor>>): The stochastic nodes in context. Each node consists
                of two tensors, where the first one is its sample value, and the second one is its likelihood

        Returns:
            (Dict<str, <Tensor, Tensor>>, str[]): Nodes and keys.The current stochastic node will be added
                into the nodes.


        Raises:
            TypeError: If type(name) not equals to str
        """
        if name in observed:
            node = observed[name]

        else:
            full_dim = 1 * 32 * 32
            node = transformed_latent_sample(shape=(sample_num, full_dim))

        logprob = transformed_latent_prob(node)

        if not reduce_sum is None:
            logprob = self.reduce_sum(logprob, reduce_sum)

        if not reduce_mean is None:
            logprob = self.reduce_mean(logprob, reduce_mean)

        nodes[name] = (node, logprob)

        return nodes, nodes.keys()

    def construct(self, observed):
        """
        Currently the BayesianNet supports any number of variables, which are storaged
        in the `nodes` dict.

        Args:
            observed (Dict<str,Tensor>): The data sample and observations. The related stochastic nodes
                will replace the sampling process with the pre-determined observations.

        Returns:
            (Dict<str, <Tensor, Tensor>>, str[]): Stochastic nodes and keys constructed in the net flow.
        """
