# Copyright 2024 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Iteration mindspore profiler"""
from argparse import ArgumentParser

import mindspore as ms
from mindspore import dataset as ds
from mindspore.train import Accuracy
from mindspore.nn.optim import Momentum
from mindspore.dataset.transforms import transforms as C
from mindspore.dataset.vision import transforms as CV
from mindspore.dataset.vision import Inter
from mindspore.common import dtype as mstype
from mindspore.common.initializer import TruncatedNormal
from mindspore.train import Model

from mindspore.common.initializer import initializer
import mindspore.ops.operations as P
from mindspore import nn, Parameter, Tensor
from mindspore import context
from mindspore.profiler import DynamicProfilerMonitor
from mindspore import Profiler


def conv(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """weight initial for conv layer"""
    weight = weight_variable()
    return nn.Conv2d(in_channels, out_channels,
                     kernel_size=kernel_size, stride=stride, padding=padding,
                     weight_init=weight, has_bias=False, pad_mode="valid")


def fc_with_initialize(input_channels, out_channels):
    """weight initial for fc layer"""
    weight = weight_variable()
    bias = weight_variable()
    return nn.Dense(input_channels, out_channels, weight, bias)


def weight_variable():
    """weight initial"""
    return TruncatedNormal(0.02)


class TinyTransformer(nn.Cell):
    def __init__(self):
        self.model = nn.Transformer(
            d_model=32,
            nhead=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            dim_feedforward=64
        )

    def construct(self, src, tgt):
        return self.model(src, tgt)


class FusedRMSNorm(nn.Cell):
    r"""
    A RMSNorm fused kernel implementation.

    Args:
        dim (tuple): The shape of the input tensor
        eps (float): The epsilon value of the denominator. Default 1e-5.
        param_init_type: The param init type.

    Inputs:
        - **x** (Tensor) - Tensor of shape (batch, seq_length, hidden_size).

    Outputs:
        - Tensor with shape (batch, seq_length, hidden_size).
    """

    def __init__(self, dim, eps=1.e-6, compute_type=mstype.float32):
        super(FusedRMSNorm, self).__init__()
        self.eps = eps
        self.compute_type = compute_type
        self.weight = Parameter(initializer("ones", (dim,), dtype=mstype.float32), parallel_optimizer=False)

        self.norm = P.RmsNorm(eps)
        self.cast = P.Cast()
        self.rcast = P.Cast()

    def construct(self, x):
        """Forward of FusedRMSNorm."""
        original_type = x.dtype
        output = self.norm(self.cast(x, self.compute_type), self.weight)[0]
        return self.rcast(output, original_type)


class LeNet5(nn.Cell):
    """Define LeNet5 network."""

    def __init__(self, num_class=10, channel=1):
        """Net init."""
        super(LeNet5, self).__init__()
        self.num_class = num_class
        self.conv1 = conv(channel, 6, 5)
        self.conv2 = conv(6, 16, 5)
        self.fc1 = fc_with_initialize(16 * 5 * 5, 120)
        self.fc2 = fc_with_initialize(120, 84)
        self.fc3 = fc_with_initialize(84, self.num_class)
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.channel = Tensor(channel)
        self.norm = FusedRMSNorm(self.num_class)

    def construct(self, data):
        """define construct."""
        output = self.conv1(data)
        output = self.relu(output)
        output = self.max_pool2d(output)
        output = self.conv2(output)
        output = self.relu(output)
        output = self.max_pool2d(output)
        output = self.flatten(output)
        output = self.fc1(output)
        output = self.relu(output)
        output = self.fc2(output)
        output = self.relu(output)
        output = self.fc3(output)
        output = self.norm(output)
        return output


def create_dataset(batch_size=32, repeat_size=1, num_parallel_workers=1):
    """create dataset for train"""
    # define dataset
    mnist_ds = ds.FakeImageDataset(num_images=batch_size * 10, image_size=(32, 32, 1),
                                   num_classes=10, base_seed=0, num_samples=batch_size * 10)

    resize_height, resize_width = 32, 32
    rescale = 1.0 / 255.0
    rescale_nml = 1 / 0.3081
    shift_nml = -1 * 0.1307 / 0.3081

    # define map operations
    resize_op = CV.Resize((resize_height, resize_width), interpolation=Inter.LINEAR)  # Bilinear mode
    rescale_nml_op = CV.Rescale(rescale_nml, shift_nml)
    rescale_op = CV.Rescale(rescale, shift=0.0)
    hwc2chw_op = CV.HWC2CHW()
    type_cast_op = C.TypeCast(mstype.int32)

    # apply map operations on images
    mnist_ds = mnist_ds.map(operations=type_cast_op, input_columns="label", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=resize_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=rescale_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=rescale_nml_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=hwc2chw_op, input_columns="image", num_parallel_workers=num_parallel_workers)

    # apply DatasetOps
    mnist_ds = mnist_ds.batch(batch_size, drop_remainder=True)
    mnist_ds = mnist_ds.repeat(repeat_size)

    return mnist_ds


class StepMonitor(ms.Callback):
    def on_train_step_begin(self, run_context):
        cb_params = run_context.original_args()
        step_num = cb_params.cur_step_num
        print(f"-------------- Step {step_num} begin ----------------")

    def on_train_step_end(self, run_context):
        cb_params = run_context.original_args()
        step_num = cb_params.cur_step_num
        print(f"-------------- Step {step_num} end ----------------")


class ProfileMonitor(ms.Callback):
    step_list = [1]

    def __init__(self, start_step, stop_step, output_path, **kwargs):
        self.start_step = start_step
        self.stop_step = stop_step
        self.output_path = output_path
        self.kwargs = kwargs
        self.profiler = None

    def step_begin(self, run_context):
        cb_params = run_context.original_args()
        step_num = cb_params.cur_step_num
        if step_num in self.start_step:
            if self.profiler is None:
                self.profiler = Profiler(start_profile=False, output_path=self.output_path, **self.kwargs)
                self.profiler.start()
                print(f"profiler start at {step_num} step")

    def step_end(self, run_context):
        cb_params = run_context.original_args()
        step_num = cb_params.cur_step_num
        if step_num in self.stop_step:
            if self.profiler is not None:
                self.profiler.analyse(step_list=self.step_list)
                self.profiler = None
                print(f"profiler stop at {step_num} step")


def train_with_profiler():
    """Train Net with profiling."""
    output_path = args.output_path
    cfg_path = args.cfg_path
    ds_train = create_dataset()
    if ds_train.get_dataset_size() == 0:
        raise ValueError("Please check dataset size > 0 and batch_size <= dataset size")

    lenet = LeNet5()
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    optim = Momentum(lenet.trainable_params(), learning_rate=0.1, momentum=0.9)
    use_dynprof = False

    if use_dynprof:
        profile_callback = DynamicProfilerMonitor(cfg_path=cfg_path, output_path=output_path)
    else:
        profile_callback = ProfileMonitor(
            start_step=[1],
            stop_step=[9],
            output_path=output_path,
            profiler_level=ms.profiler.ProfilerLevel.Level2,
            with_stack=True,
            profile_memory=True,
            data_process=True,
            data_simplification=False
        )
    step_cb = StepMonitor()
    model = Model(lenet, loss_fn=loss, optimizer=optim, metrics={'acc': Accuracy()})
    model.train(1, ds_train, callbacks=[profile_callback, step_cb], dataset_sink_mode=False)


if __name__ == '__main__':
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=5)
    context.set_context(jit_level="O2")
    parser = ArgumentParser(description='test dynamic profiler')
    parser.add_argument('--target', type=str, default='Ascend')
    parser.add_argument('--mode', type=int, default=0)
    parser.add_argument('--cfg_path', type=str, default="./dyn_cfg")
    parser.add_argument('--output_path', type=str, default="./profiler_output")
    args = parser.parse_args()
    train_with_profiler()
