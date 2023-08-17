
import pytest
import mindspore as ms
from mindspore import jit_class, jit

ms.set_context(mode=ms.GRAPH_MODE)


@jit_class
class FormulaNode:
    def __init__(self, data):
        self.data = data

    def compute(self):
        return self.data


@jit_class
class ParseNode:
    def __init__(self):
        self.first_nodes = [FormulaNode(2)]
        self.second_nodes = [FormulaNode(3)]

    def compute(self):
        first_result = self.parse_node(self.first_nodes)
        second_result = self.parse_node(self.second_nodes)
        return first_result + second_result

    def parse_node(self, formula_nodes):
        res = formula_nodes[0].compute()
        return res


@jit
def run_test():
    return ParseNode().compute()


@pytest.mark.level0
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_arm_ascend_training
@pytest.mark.platform_x86_ascend_training
@pytest.mark.env_onecard
def test_jit_class_reuse():
    """
    Feature: Jit Class
    Description: Test improper reuse of graphs
    Expectation: No exception.
    """
    assert run_test() == 5
