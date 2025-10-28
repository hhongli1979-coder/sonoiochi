from mindspore.common import Tensor
from mindspore._c_expression import NoFallbackGuard

class DTensor(Tensor):

    def __new__(cls, t):
        r = super().__new__(cls)
        r.local = t
        return r

    def __fallback__(cls, func, args={}, kwargs=None):
        if kwargs is None:
            kwargs = {}

        # find infer_layerout strategy with func
        # todo: new_args, new_kwargs = infer_layout(args)

        with NoFallbackGuard():
            return func(*args, **kwargs) + 1

        # todo: wrap output from Tensor to DTensor
