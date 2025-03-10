from mindspore import Tensor, ops, nn
import mindspore as ms
import os

class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.max_norm = 1

    def construct(self, x):
        return ops.clip_by_norm(x, max_norm=self.max_norm)

def test_clip_by_norm():
    """
    Feature: Export anf graph in onnx text format
    Description: Test exporting anf graph in onnx text format
    Expectation: Export anf graph in onnx text format successfully
    """
    ms.set_context(mode=ms.GRAPH_MODE)
    ms.set_context(save_graphs=True, save_graphs_path='IRs')
    os.environ['MS_DEV_DUMP_IR_PASSES'] = 'validate,graph_build'
    os.environ['MS_DEV_ONNX_IR_PASSES'] = 'validate,graph_build'

    x = Tensor([[0.8748, 0.1425, 0.0076], [0.7721, 0.4084, 0.0552], [4.6376, 0.2914, 2.1120]])
    net = Net()
    out = net(x)
    print(out.asnumpy())
