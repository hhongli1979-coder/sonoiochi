# Copyright 2023 Huawei Technologies Co., Ltd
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
"""Distributed Data Parallel Example"""
import os
import time
import mindspore as ms
import numpy as np
import mindspore.dataset as ds
from mindspore import nn
from mindspore.common.initializer import One, Normal
from mindspore.communication import init, get_rank, get_group_size
from mindspore.distributed import DistributedDataParallel, DistributedDataParallelPy
from mindspore import Tensor
from mindspore.mint.optim import AdamW
from mindspore.mint.distributed.distributed import init_process_group, get_rank
from mindspore.communication import GlobalComm
from mindspore import Parameter, Tensor, ops, nn

def get_data_parallel_group():
    return GlobalComm.WORLD_COMM_GROUP

class Network(nn.Cell):
    """Network"""
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.unused_cell0 = nn.Dense(10, 10, weight_init="normal", bias_init="zeros")
        self.head = nn.Dense(10, 10, weight_init="normal", bias_init="zeros")
        self.dense_relu_sequential = nn.SequentialCell(
            nn.Dense(28*28, 512, weight_init="normal", bias_init="zeros"),
            nn.ReLU(),
            nn.Dense(512, 512, weight_init="normal", bias_init="zeros"),
            nn.Dense(512, 4096, weight_init="normal", bias_init="zeros"),
            nn.Dense(4096, 512, weight_init="normal", bias_init="zeros"),
            nn.Dense(512, 512, weight_init="normal", bias_init="zeros"),
            nn.ReLU(),
            nn.Dense(512, 10, weight_init="normal", bias_init="zeros")
        )
        self.unused_cell1 = nn.Dense(10, 10, weight_init="normal", bias_init="zeros")

    def construct(self, x):
        x = self.flatten(x)
        logits = self.dense_relu_sequential(x)
        logits = self.head(logits)
        print("debugging in the forward, x:", x.sum(), self.head.weight.sum(), logits.sum(), flush=True)
        return logits

def generate_fake_dataset(batch_size, num_samples):
    import numpy as np
    np.random.seed(get_rank())
    # print("rank is %f", get_rank())
    data = np.random.rand(num_samples, 1, 28, 28).astype(np.float32)
    labels = np.random.randint(0, 10, size=(num_samples,)).astype(np.int32)
    # np.save("ms_data", data)
    # np.save("ms_labels", labels)
    return ds.NumpySlicesDataset((data, labels), shuffle=False).batch(batch_size)

class Accumulator():
    def __init__(self, optimizer, accumulate_step, clip_norm=1.0):
        self.optimizer = optimizer
        self.clip_norm = clip_norm
        self.inner_grads = optimizer.parameters.clone(prefix="accumulate_", init='zeros')
        self.zeros = optimizer.parameters.clone(prefix="zeros_", init='zeros')
        #self.counter = Parameter(Tensor(1, ms.int32), 'counter_')
        self.counter = 1
        assert accumulate_step > 0
        self.accumulate_step = accumulate_step
        self.map = ops.HyperMap()
        self.grad_reducer = nn.DistributedGradReducer(optimizer.parameters, mean=True, group=get_data_parallel_group())

    def __call__(self, grads):
        # 将单步获得的梯度累加至Accumulator的inner_grads
        self.map(ops.partial(ops.assign_add), self.inner_grads, grads)
        # for grad in grads:
        #     print(f"batch grad sum {grad.value().sum()} from rank {get_rank()}")
        # if self.counter % self.accumulate_step != 0:
            # for grad in self.inner_grads:
            #     print(f"grad sum {grad.value().sum()} from rank {get_rank()}")
        if self.counter % self.accumulate_step == 0:
            self.inner_grads = self.grad_reducer(self.inner_grads)
            # for grad in self.inner_grads:
            #     print(f"grad sum {grad.value().sum()} from rank {get_rank()}")
            # 如果达到累加步数，进行参数优化更新
            self.optimizer(self.inner_grads)
            print(f"debugging, optimize trigger, with counter {self.counter} and accumulate_step {self.accumulate_step}", flush=True)
            # 完成参数优化更新后，清零inner_grads
            self.map(ops.partial(ops.assign), self.inner_grads, self.zeros)
        # 计算步数加一
        # ops.assign_add(self.counter, Tensor(1, ms.int32))
        self.counter += 1
        return True
    
def train_step_full_batch(net, data_set, grad_fn, optimizer, enable_ddp_flag):
    loss = []
    for epoch in range(1):
        i = 0
        for image, label in data_set:
            net.zero_grad()
            start_time = time.time()
            (loss_value, _), grads = grad_fn(image, label)
            if not enable_ddp_flag:
                net.final_grad_reduce()
            optimizer(grads)
            loss.append(loss_value.asnumpy())
            end_time = time.time()
            print("epoch: %s, step: %s, loss is %.15f, time is %.2f ms rank %s" % (epoch, i, loss_value, (end_time - start_time) * 1000, get_rank()))
            i += 1
    return loss

def train_step_dgr_accumulate(data_set, grad_fn, accumulator):
    for epoch in range(1):
        loss = []
        i = 0
        for image, label in data_set:
            # print("python input:", image, label, flush=True)
            start_time = time.time()
            (loss_value, _), grads = grad_fn(image, label)
            # print("raw python grads:", grads, flush=True)
            accumulator(grads)
            loss.append(loss_value.asnumpy())
            end_time = time.time()
            print("epoch: %s, step: %s, loss is %.15f, time is %.2f ms, from %s" % (epoch, i, loss_value, (end_time - start_time) * 1000, get_rank()))
            i += 1
    return loss

def train_step_ddp_accumulate(net, data_set, grad_fn, optimizer, accu_steps):
    for epoch in range(1):
        i = 0
        loss = []
        accu_count = 1
        for image, label in data_set:
            # print("cpp input:", image, label, flush=True)
            start_time = time.time()
            if accu_count < accu_steps:
                with net.no_sync():
                    (loss_value, _), grads = grad_fn(image, label)
                    accu_count += 1
                    # print("raw cpp grads0:", loss_value, grads, flush=True)
            else:
                (loss_value, _), grads = grad_fn(image, label)
                if isinstance(net, DistributedDataParallelPy):
                    net.final_grad_reduce()
                # print("raw cpp grads1:", loss_value, grads, flush=True)
                optimizer(grads)
                print(f"debugging, optimize trigger with accu_count {accu_count} and accu_steps {accu_steps}", flush=True)

                bucket_ckpt = {}
                # for idx, target in enumerate(net.reducer.get_bucket_for_debug()):
                #     bucket_ckpt[f"bucket.gradients.{idx}"] = target
                #     print("cpp debug data:", f"bucket.gradients.{idx}", target.shape, target.sum(), flush=True)
                # net.reducer.dump_classinfo_debug()
                net.dump_localinfo("./cur.pth")
                net.zero_grad()#看下位置
                accu_count = 1
            loss.append(loss_value.asnumpy())
            end_time = time.time()
            print("epoch: %s, step: %s, loss is %.15f, time is %.2f ms rank %s" % (epoch, i, loss_value, (end_time - start_time) * 1000, get_rank()))
            i += 1
    return loss
        
def test_full_batch_DDP_without_bucket_rebuilt():
    ms.set_context(device_target='Ascend', mode=ms.PYNATIVE_MODE, pynative_synchronize=False, deterministic='ON')
    init_process_group()
    ms.set_seed(1)
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    net = DistributedDataParallelPy(module=net,
                                    bucket_size=25,
                                    average_in_collective=True,
                                    enable_mem_align=False,
                                    process_group=GlobalComm.WORLD_COMM_GROUP,
                                    find_unused_parameters=False)

    def forward_fn(data, target):
        """forward propagation"""
        logits = net(data)
        loss = loss_fn(logits, target)
        return loss, logits

    enable_ddp_flag = False
    optimizer = AdamW(net.trainable_params(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()
    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True)
    loss_dgr = train_step_full_batch(net,data_set, grad_fn, optimizer, enable_ddp_flag)

    enable_ddp_flag = True
    ms.set_seed(1)
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    net = DistributedDataParallel(module=net,
                                bucket_cap_mb=None,
                                average_in_collective=True,
                                static_graph=False,
                                reducer_mode="CppReducer")

    optimizer = AdamW(net.trainable_params(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()
    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True) 
    loss_ddp = train_step_full_batch(net, data_set, grad_fn, optimizer, enable_ddp_flag)

    assert np.allclose(loss_ddp, loss_dgr, 1e-12, 1e-12)
 
def test_full_batch_DDP_with_bucket_rebuilt():
    ms.set_context(device_target='Ascend', mode=ms.PYNATIVE_MODE, pynative_synchronize=False, deterministic='ON')
    init_process_group()
    ms.set_seed(1)
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    net = DistributedDataParallelPy(module=net,
                                    bucket_size=25,
                                    average_in_collective=True,
                                    enable_mem_align=False,
                                    process_group=GlobalComm.WORLD_COMM_GROUP,
                                    find_unused_parameters=False)
    def forward_fn(data, target):
        """forward propagation"""
        logits = net(data)
        loss = loss_fn(logits, target)
        print("in forward:", data, loss, flush=True)
        return loss, logits

    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True)
    optimizer = AdamW(net.trainable_params(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()

    enable_ddp_flag = False
    loss_dgr = train_step_full_batch(net, data_set, grad_fn, optimizer, enable_ddp_flag)
    for buffer in net.buffers:
        for bucket in buffer.buckets:
            target = bucket.grad_data
            print("python debug data:", target.shape, target.sum(), flush=True)

    enable_ddp_flag = True
    ms.set_seed(1)
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    net = DistributedDataParallel(module=net,
                                bucket_cap_mb=None,
                                average_in_collective=False,
                                static_graph=True,
                                reducer_mode="CppReducer")
    optimizer = AdamW(net.trainable_params(), 1e-4)
    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True)
    loss_fn = nn.CrossEntropyLoss()
    loss_ddp = train_step_full_batch(net,data_set, grad_fn, optimizer, enable_ddp_flag)
    bucket_ckpt = {}
    for idx, target in enumerate(et.reducer.get_bucket_for_debug()):
        bucket_ckpt[f"bucket.gradients.{idx}"] = target
        print("cpp debug data:", target.name, target.shape, target.sum(), flush=True)

    print("final loss:", loss_ddp, loss_dgr, flush=True)

    assert np.allclose(loss_ddp, loss_dgr, 1e-12, 1e-12)
       
def test_accumulate_batch_DDP_with_bucket_rebuilt():
    ms.set_context(device_target='Ascend', mode=ms.PYNATIVE_MODE, pynative_synchronize=True, deterministic='ON')
    init_process_group()
    ms.set_seed(1)
    accu_steps = 4
    accu_count = 1
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    net = DistributedDataParallel(module=net,
                                bucket_cap_mb=None,
                                average_in_collective=True,
                                static_graph=True,
                                reducer_mode="CppReducer")
    optimizer = AdamW(net.trainable_params(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()

    def forward_fn(data, target):
        """forward propagation"""
        logits = net(data)
        loss = loss_fn(logits, target) / accu_steps
        return loss, logits

    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True)
    loss_ddp = train_step_ddp_accumulate(net, data_set, grad_fn, optimizer, accu_steps)

    ms.set_seed(1)
    accu_steps = 4
    accu_count = 1
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    optimizer = AdamW(net.trainable_params(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()
    accumulator = Accumulator(optimizer, accu_steps)
    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True)
    loss_dgr = train_step_dgr_accumulate(data_set, grad_fn, accumulator)

    assert np.allclose(loss_ddp, loss_dgr, 1e-12, 1e-12)
    
def test_accumulate_batch_DDP_without_bucket_rebuilt():
    ms.set_context(device_target='Ascend', mode=ms.PYNATIVE_MODE, pynative_synchronize=True, deterministic='ON')
    init_process_group()
    ms.set_seed(1)
    accu_steps = 4
    accu_count = 1
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    net = DistributedDataParallel(module=net,
                                bucket_cap_mb=None,
                                average_in_collective=True,
                                static_graph=False,
                                find_unused_parameters=True,
                                reducer_mode="CppReducer")

    optimizer = AdamW(net.trainable_params(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()
    accumulator = Accumulator(optimizer, accu_steps)
    
    def forward_fn(data, target):
        """forward propagation"""
        logits = net(data)
        loss = loss_fn(logits, target) / accu_steps
        # print("in forward:", data, loss, flush=True)
        return loss, logits

    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True)
    loss_ddp = train_step_ddp_accumulate(net, data_set, grad_fn, optimizer, accu_steps)

    ms.set_seed(1)
    accu_steps = 4
    accu_count = 1
    data_set = generate_fake_dataset(batch_size=32, num_samples=320)
    net = Network()
    optimizer = AdamW(net.trainable_params(), 1e-4)
    loss_fn = nn.CrossEntropyLoss()
    accumulator = Accumulator(optimizer, accu_steps)
    grad_fn = ms.value_and_grad(forward_fn, None, net.trainable_params(), has_aux=True)
    loss_dgr = train_step_dgr_accumulate(data_set, grad_fn, accumulator)

    assert np.allclose(loss_ddp, loss_dgr, 1e-12, 1e-12)
    


# test_full_batch_DDP_with_bucket_rebuilt()
# test_full_batch_DDP_without_bucket_rebuilt()
# test_accumulate_batch_DDP_with_bucket_rebuilt()
# test_accumulate_batch_DDP_without_bucket_rebuilt()