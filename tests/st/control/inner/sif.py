from mindspore import context
from mindspore import Tensor, nn
from mindspore.ops import composite as C
from mindspore.common import dtype as mstype

grad_all = C.GradOperation(get_all=True)
context.set_context(save_graphs=True,save_graphs_path="./ir_sif")


class SingleIfNet(nn.Cell):
    def construct(self, x, y):
        if x < y:
            y += x
        return y




class GradNet(nn.Cell):
    def __init__(self, net):
        super(GradNet, self).__init__()
        self.net = net

    def construct(self, *inputs):
        return grad_all(self.net)(*inputs)


def control_flow_single_if(input_net, x, y):
    # graph mode
    context.set_context(mode=context.GRAPH_MODE)
    net = input_net()
    grad_net = GradNet(net)
    graph_forward_res = net(x, y)
    graph_backward_res = grad_net(x, y)
 # pynative mode
    context.set_context(mode=context.PYNATIVE_MODE)
    net = input_net()
    grad_net = GradNet(net)
    pynative_forward_res = net(x, y)
    pynative_backward_res = grad_net(x, y)

    assert graph_forward_res == pynative_forward_res
    assert graph_backward_res == pynative_backward_res


def test_single_if():
    x = Tensor(2, mstype.int32)
    y = Tensor(5, mstype.int32)
    control_flow_single_if(SingleIfNet, x, y)

test_single_if()


