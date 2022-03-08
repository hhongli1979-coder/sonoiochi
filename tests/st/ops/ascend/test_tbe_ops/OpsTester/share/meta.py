from mindspore import context
from mindspore.nn import Cell
from mindspore.ops import Primitive
from mindspore import default_config
import numpy as np
import os
from mindspore import log as logger

env_dist = os.environ


class MetaFactory:
    def __init__(self):
        self._default_context()
        self._set_context_from_env()
        self.device_target = context.get_context('device_target')


    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return

    def __del__(self):
        return

    @staticmethod
    def _default_context():
        target_dict = {
            'ascend or cpu': "Ascend",
            'gpu or cpu': "GPU",
            'cpu': "CPU"
        }
        context.set_context(mode=context.GRAPH_MODE)
        default_target = default_config.__device_target__
        context.set_context(device_target=target_dict[default_target])

    @staticmethod
    def _set_context_from_env():
        mode_dict = {
            'GRAPH': context.GRAPH_MODE,
            'GRAPH_MODE': context.GRAPH_MODE,
            'CONTEXT.GRAPH_MODE': context.GRAPH_MODE,
            'PYNATIVE': context.PYNATIVE_MODE,
            'PYNATIVE_MODE': context.PYNATIVE_MODE,
            'CONTEXT.PYNATIVE_MODE': context.PYNATIVE_MODE
        }
        if 'CONTEXT_MODE' in os.environ:
            mode_key = os.environ['CONTEXT_MODE'].upper()
            context.set_context(mode=mode_dict[mode_key])
        if 'CONTEXT_DEVICE_TARGET' in os.environ:
            context.set_context(device_target=os.environ['CONTEXT_DEVICE_TARGET'])
        if 'CONTEXT_ENABLE_SPARSE' in os.environ:
            context.set_context(enable_sparse=True)
        if 'CONTEXT_ENABLE_GRAPH_KERNEL' in os.environ:
            context.set_context(enable_graph_kernel=True)


    @staticmethod
    def _save_graphs(save_graph_flag=False, save_graph_path="."):
        context.set_context(save_graphs=save_graph_flag, save_graphs_path=save_graph_path)


class OpsFactory(MetaFactory):
    def __init__(self, dtype=np.float16):
        super().__init__()
        self.dtype = dtype
        if self.dtype == np.float16:
            self.loss = 1e-3
        elif self.dtype == np.float32:
            self.loss = 1e-4
        elif self.dtype == np.float64:
            self.loss = 1e-5
        else:
            self.loss = 0

        seed = np.random.randint(2 ** 32)
        np.random.seed(seed)
        logger.info("set seed: {}".format(seed))

    def forward_mindspore_impl(self, *args, **kwargs):
        raise NotImplementedError

    def forward_pytorch_impl(self, *args, **kwargs):
        raise NotImplementedError

    def forward_tensorflow_impl(self, *args, **kwargs):
        raise NotImplementedError

    def forward_numpy_impl(self, *args, **kwargs):
        raise NotImplementedError

    def grad_mindspore_impl(self, *args, **kwargs):
        raise NotImplementedError

    def grad_pytorch_impl(self, *args, **kwargs):
        raise NotImplementedError

    def grad_tensorflow_impl(self, *args, **kwargs):
        raise NotImplementedError

    def grad_numpy_impl(self, *args, **kwargs):
        raise NotImplementedError

    def forward_cmp(self):
        raise NotImplementedError

    def grad_cmp(self, *args, **kwargs):
        raise NotImplementedError


class AnyNetFactory(MetaFactory):
    class AnyNet(Cell):
        def __init__(self, op_obj, *primitve_constant_args):
            super().__init__()
            self.net = op_obj
            self.primitve_constant_args = primitve_constant_args

        def construct(self, *inputs):
            return self.net(*inputs, *self.primitve_constant_args)

    def __init__(self, net, *primitve_constant_args):
        super().__init__()
        if isinstance(net, Cell):
            self.net = net
        elif isinstance(net, Primitive):
            self.net = AnyNetFactory.AnyNet(net, *primitve_constant_args)
        else:
            raise ValueError('unrecognized net type')

    def __call__(self, *args):
        return self.net(*args)
