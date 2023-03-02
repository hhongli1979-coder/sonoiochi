import mindspore as ms
from mindspore import ops
from mindspore import context

context.set_context(save_graphs=True, save_graphs_path="./graph_ir")


def test_ops_func():
    @ms.jit
    def test_net(x, y):
        out1 = ops.add(x, x)
        out2 = ops.add(y, y)
        return out1*out2

    input_x = ms.Tensor([1])
    input_y = ms.Tensor([2])
    test_net(input_x, input_y)
