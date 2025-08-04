from mindpsore import nn, mint


class BatchDimSpec:
    """
    指定Tensor的batch维度。

    Attributes:
        batch_dim(int): batch维度。
    """
    __slots__ = ("batch_dim",)

    def __init__(self, batch_dim):
        if not isinstance(batch_dim, int):
            raise TypeError(f"batch_dim must be int.")
        self.batch_dim = batch_dim

    def __repr__(self):
        return f"BatchDimSpec({self.batch_dim})"

    def __str__(self):
        return f"BatchDim(dim={self.batch_dim})"

    @staticmethod
    def from_tuple(batch_dims):
        if not isinstance(batch_dims, tuple):
            raise TypeError(f"batch_dims must be tuple.")
        return tuple(BatchDimSpec(dim) for dim in batch_dims)

    @staticmethod
    def from_dict(batch_dims):
        if not isinstance(batch_dims, dict):
            raise TypeError(f"batch_dims must be dict.")
        return {k: BatchDimSpec(v) for k, v in batch_dims.items()}


class _MicroBatch(nn.Cell):
    def __init__(self, micro_batch_num, args_batch_dim, kwargs_batch_dim):
        super().__init__()
        self.micro_batch_num = micro_batch_num
        self.args_batch_dim = args_batch_dim
        self.kwargs_batch_dim = kwargs_batch_dim

    def construct(self, args, kwargs):
        args_split = []
        for index, cur_arg in enumerate(args):
            cur_arg_batch_dim = 0
            if self.args_batch_dim is not None:
                cur_arg_batch_dim = self.args_batch_dim[index].batch_dim
            if cur_arg_batch_dim is not None:
                arg_split = mint.split(cur_arg, self.micro_batch_num, dim=cur_arg_batch_dim)
            else:
                arg_split = cur_arg
            args_split.append(arg_split)
        kwargs_split = {}
        for key, cur_kwarg in kwargs:
            cur_kwarg_batch_dim = 0
            if self.kwargs_batch_dim is not None:
                cur_kwarg_batch_dim = self.kwargs_batch_dim[key]
            if cur_kwarg_batch_dim is not None:
                kwarg_split = mint.split(cur_kwarg, self.micro_batch_num, dim=cur_kwarg_batch_dim)
            else:
                kwarg_split = cur_kwarg
            kwargs_split[key] = kwarg_split
        return args_split, kwargs_split


