"""
msrun --worker_num=1 --local_worker_num=1 --master_addr=127.0.0.1 --master_port=10969 --join=True --log_dir=./log_output python test_hsdp_hook.py
"""
import numpy as np
import mindspore as ms
from mindspore import nn, ops
from mindspore.communication import init, get_rank
from mindspore.parallel.auto_parallel import AutoParallel
import time

ms.context.set_context(mode=ms.GRAPH_MODE)

def init_env():
    ms.runtime.set_memory(max_size="28GB")
    init()
    ms.set_seed(1)

def test_parameter_hsdp_hooks():
    init_env()

    class Net(nn.Cell):
        def __init__(self) -> None:
            super().__init__()
            self.weight = ms.Parameter(ms.Tensor(np.arange(1, 17, dtype=np.float32).reshape(4, 4)), name="weight")
            self.matmul = ops.MatMul().shard(((1, 1), (1, 1)))

        def construct(self, x):
            return self.matmul(self.weight, x) # 4x4, 4x2

    def hook_func(param):
        return ops.AllGather()(param)

    def grad_hook_func(sched):
        def grad_hook_func_inner(grad):
            ops.AssignAdd()(sched.acc_grad, grad)
            if sched.require_grad_sync:
                print ("sched.acc_grad >>> ", sched.acc_grad)
                return ops.ReduceScatter(ops.ReduceOp.SUM)(sched.acc_grad)
            return ops.ZerosLike()(grad)
        return grad_hook_func_inner

    class Scheduler(nn.Cell):
        def __init__(self, net) -> None:
            super().__init__()
            self.acc_grad = ms.Parameter(ops.ZerosLike()(net.weight))
            self.require_grad_sync = ms.Parameter(ms.Tensor(False))

    data = ms.Tensor(np.arange(1, 9, dtype=np.float32).reshape(4, 2))
    rank = get_rank()

    net = Net()
    scheduler = Scheduler(net)

    net.weight._register_hsdp_hook(hook_func, grad_hook_func(scheduler))

    grad_net = ms.value_and_grad(net, weights=net.trainable_params())
    parallel_net = AutoParallel(grad_net, parallel_mode="semi_auto")
    parallel_net.set_train(True)

    # Micro Step 1
    output = parallel_net(data)
    (out, grad) = output
    (x_grad, w_grad) = grad
    time.sleep(rank)
    print (f"step 1 rank:{rank} out: ", out)
    print (f"step 1 rank:{rank} x_grad: ", x_grad)
    print (f"step 1 rank:{rank} w_grad: ", w_grad)

    # Mirco Step 2
    output = parallel_net(data)
    (out, grad) = output
    (x_grad, w_grad) = grad
    time.sleep(rank)
    print (f"step 2 rank:{rank} out: ", out)
    print (f"step 2 rank:{rank} x_grad: ", x_grad)
    print (f"step 2 rank:{rank} w_grad: ", w_grad)

    # Micro Step 3
    scheduler.require_grad_sync.set_data(ms.Tensor(True))
    output = parallel_net(data)
    (out, grad) = output
    (x_grad, w_grad) = grad
    time.sleep(rank)
    print (f"step 3 rank:{rank} out: ", out)
    print (f"step 3 rank:{rank} x_grad: ", x_grad)
    print (f"step 3 rank:{rank} w_grad: ", w_grad)

test_parameter_hsdp_hooks()
