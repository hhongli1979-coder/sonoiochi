# Copyright 2025 Huawei Technologies Co., Ltd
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
"""base shard"""
import os
import time
import numpy as np
import mindspore as ms
import mindspore.communication.management as D
from mindspore import nn, Tensor
from mindspore.parallel import Layout, hsdp, init_parameters
from mindspore.nn.utils import no_init_parameters
from mindspore.common.initializer import initializer
from mindspore.train.serialization import save_checkpoint, load_checkpoint

learning_rate = 0.01
epochs = 2

class SimpleModel(nn.Cell):
    """simple model"""
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weight = ms.Parameter(initializer("ones", [input_size, output_size], ms.float32), name='weight')
        self.relu = ms.mint.nn.ReLU()

    def construct(self, x):
        x = ms.mint.matmul(x, self.weight)
        x = self.relu(x)
        x = ms.mint.sum(x)
        return x


def create_dtensor(data, layout):
    """create_dtensor"""
    tensor = Tensor(data, dtype=ms.float32)
    return tensor.local_to_global(layout)


def run_model(x, model, parallel=False, save_ckpt_epoch=None, load_ckpt_epoch=None):
    """rum model"""
    def forward_fn(data):
        logits = model(data)
        return logits

    optimizer = nn.Adam(model.trainable_params(), learning_rate=learning_rate)
    if parallel is False:
        grad_fn = ms.value_and_grad(forward_fn, None, optimizer.parameters, has_aux=False)
    else:
        grad_fn = ms.parallel.parallelize_value_and_grad(forward_fn, optimizer.parameters)

    if load_ckpt_epoch is not None:
        file_path = f"{D.get_rank()}/parallel_params.safetensors"
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"The file {file_path} is not exist")
        load_checkpoint(f"{D.get_rank()}/parallel_params.safetensors", optimizer, format="safetensors")

    ret_loss = None
    ret_grads = None
    for epoch in (range(epochs) if load_ckpt_epoch is None else range(load_ckpt_epoch + 1, epochs)):
        start = time.time()
        (loss_value, grads) = grad_fn(x)
        optimizer(grads)
        end = time.time()
        ret_loss = loss_value
        ret_grads = grads
        print(f"Epoch: {epoch+1}/{epochs}, Loss: {loss_value}, Time: {end - start}")
        if save_ckpt_epoch is not None and save_ckpt_epoch == epoch:
            if not os.path.exists(f"{D.get_rank()}"):
                os.mkdir(f"{D.get_rank()}")
            save_checkpoint(optimizer, f"{D.get_rank()}/parallel_params", integrated_save=False,
                            format="safetensors")
    return ret_loss, ret_grads


def run_standalone(training_data_config):
    """run standalone training"""
    batch_size, input_size, output_size = training_data_config
    standalone_x = Tensor(np.ones([batch_size, input_size]).astype(np.float32), dtype=ms.float32)
    standalone_model = SimpleModel(input_size, output_size)
    standalone_loss, standalone_grads = run_model(standalone_x, standalone_model)
    return standalone_loss, standalone_grads


def run_parallel(parallel_strategy, training_data_config, save_ckpt_epoch=None, load_ckpt_epoch=None):
    """run parallel trraining"""
    dp, mp, hsdp_shard_size = parallel_strategy
    batch_size, input_size, output_size = training_data_config
    local_batch_size = batch_size // dp
    local_input_size = input_size // mp
    local_x = np.ones([local_batch_size, local_input_size]).astype(np.float32)
    layout = Layout((dp, mp), ("dp", "mp"))
    x_layout = layout("dp", "mp")
    w_layout = layout("mp", "None")
    out_layout = layout()
    relu_strategy = ((layout("dp", "None"),), (layout("dp", "None"),))

    # step 1: define network with no init parameters
    with no_init_parameters():
        model = SimpleModel(input_size, output_size)

    # step 2: shard
    model.shard(in_strategy=(x_layout,), out_strategy=(out_layout,), parameter_plan={"weight": w_layout})
    model.relu.shard(in_strategy=relu_strategy[0], out_strategy=relu_strategy[1])

    # step 3: hsdp
    model = hsdp(model, shard_size=hsdp_shard_size, threshold=0)

    # step 4: init parameters
    model = init_parameters(model)

    x = create_dtensor(local_x, x_layout)
    parallel_loss, parallel_grads = run_model(x, model, parallel=True,
                                              save_ckpt_epoch=save_ckpt_epoch, load_ckpt_epoch=load_ckpt_epoch)
    return parallel_loss, parallel_grads


def base_case(dp, mp, hsdp_shard_size):
    """base case"""
    D.init()
    input_size, output_size, batch_size = 32, 2, 4
    training_data_config = (batch_size, input_size, output_size)
    parallel_strategy = (dp, mp, hsdp_shard_size)

    # standalone
    standalone_loss, standalone_grads = run_standalone(training_data_config)

    # parallel
    parallel_loss, parallel_grads = run_parallel(parallel_strategy, training_data_config)

    # compare loss
    assert np.allclose(standalone_loss.asnumpy(), parallel_loss.asnumpy(), 0.001, 0.001)

    # compare grad
    if hsdp_shard_size < 0:
        hsdp_shard_size = dp

    standalone_grad = standalone_grads[0].asnumpy()
    # note: this way of obtaining grad slice is a simplified way, not a strict way
    local_input_size = input_size // mp
    local_output_size = output_size
    standalone_grad_slice = standalone_grad[:local_input_size // hsdp_shard_size, :local_output_size]
    parallel_grad = parallel_grads[0].asnumpy()
    assert np.allclose(standalone_grad_slice, parallel_grad, 0.001, 0.001)


def resume_training(dp, mp, hsdp_shard_size):
    """resume training"""
    D.init()
    input_size, output_size, batch_size = 32, 2, 4
    training_data_config = (batch_size, input_size, output_size)
    parallel_strategy = (dp, mp, hsdp_shard_size)

    # run parallel with save safetensors on epoch 0
    parallel_loss, parallel_grads = run_parallel(parallel_strategy, training_data_config, save_ckpt_epoch=0)

    # run parallel with load safetensors using epoch 0
    parallel_loss_resume, parallel_grads_resume = run_parallel(parallel_strategy, training_data_config,
                                                               load_ckpt_epoch=0)

    # compare loss and grad
    assert np.allclose(parallel_loss.asnumpy(), parallel_loss_resume.asnumpy(), 0.001, 0.001)
    assert np.allclose(parallel_grads[0].asnumpy(), parallel_grads_resume[0].asnumpy(), 0.001, 0.001)


def test_base_shard():
    '''
    Feature: with no_init_parameters + cell shard + hsdp + init param + loss repeat + partial.
    Description: Test base shard.
    Expectation: Run success.
    '''
    base_case(dp=4, mp=2, hsdp_shard_size=4)


def test_resume_training():
    """
    Feature: resume training with no_init_parameters + cell shard + hsdp + init param + loss repeat + partial.
    Description: Test base shard resume training.
    Expectation: Run success.
    """
    resume_training(dp=4, mp=2, hsdp_shard_size=4)
