import mindspore as ms
import numpy as np
from ...meta import MetaFactory
import mindspore.ops.composite as C
from mindspore import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...meta import OpsFactory
from mindspore.common import set_seed


class Poisson(Cell, MetaFactory):

    def __init__(self, shape, mean, seed=0):
        super().__init__()
        MetaFactory.__init__(self)
        self.shape = shape
        self.mean = mean
        self.seed = seed

    def construct(self):
        return C.poisson(shape=self.shape, mean=self.mean, seed=self.seed)


class PoissonFactory(OpsFactory):

    def __init__(self, input_shape, mean_shape, seed=0, dtype=np.float32, flag=False):
        super().__init__(dtype=dtype)
        self.flag = flag
        self.input_shape = input_shape
        self.seed = seed
        if self.flag:
            self.mean_np = mean_shape
        else:
            self.mean_np = np.random.randint(low=1, high=10, size=mean_shape).astype(dtype)

    def forward_mindspore_impl(self):
        output = Poisson(self.input_shape, Tensor(self.mean_np), self.seed)()
        assert ms.issubclass_(output.dtype, ms.int32)
        return output.asnumpy()

    def forward_cmp(self):
        set_seed(self.seed)
        out_mindspore = self.forward_mindspore_impl()
        if (self.seed != 0):
            set_seed(self.seed)
            out_mindspore2 = self.forward_mindspore_impl()
            allclose_nparray(out_mindspore, out_mindspore2, self.loss, self.loss)
