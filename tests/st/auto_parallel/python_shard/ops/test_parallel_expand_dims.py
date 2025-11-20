import pytest
import numpy as np
import mindspore as ms
import mindspore.communication.management as D
from mindspore import nn, Tensor, ops
from mindspore.parallel import Layout
from mindspore.parallel._tensor import _load_tensor_by_layout

D.init()

def setup_module():
    ms.context.set_context(mode=ms.context.PYNATIVE_MODE, device_target="Ascend")


class SimpleExpandNet(nn.Cell):
    """Net: ExpandDims then elementwise add"""
    def __init__(self, axis):
        super().__init__()
        self.axis = axis
        self.expand = ops.ExpandDims()

    def construct(self, x, w):
        x = self.expand(x, self.axis)
        x = x + w
        return x


class AllGatherNet(nn.Cell):
    """Identity net used to trigger all-gather according to in_strategy"""
    def construct(self, x):
        return x


def create_dtensor(data, layout):
    """Attach layout to local tensor and uplift to global/dtensor"""
    return data.local_to_global(layout)


def print_layout_info(tensor, name):
    """Debug print for layout"""
    if hasattr(tensor, 'layout') and tensor.layout is not None:
        layout_dict = tensor.layout.to_dict()
        print(f"{name} Layout:")
        print(f"  device_matrix: {layout_dict['device_matrix']}")
        print(f"  tensor_map: {layout_dict['tensor_map']}")
        print(f"  alias_name: {layout_dict['alias_name']}")
        print(f"  rank_list: {layout_dict['rank_list'][:8]}...")
    else:
        print(f"{name} has no layout information")


def run_scenario_parallel(scenario_name, x_layout, w_layout, axis, x, w):
    """Generate dtensor, run the network, and perform an all-gather"""
    print(f"\n{'='*80}")
    print(f"Scenario: {scenario_name}")
    print('='*80)

    # Create Dtensor
    x = create_dtensor(x, x_layout)
    w = create_dtensor(w, w_layout)
    print_layout_info(x, "Input X")
    print_layout_info(w, "Input W")

    # Net
    net = SimpleExpandNet(axis=axis)
    y = net(x, w)  
    print_layout_info(y, "Output before AllGather")

    dev_mat = Layout((8,), ("all_dev",))
    tensor_map = ["None"] * len(y.shape) 
    allgather_net = AllGatherNet()
    allgather_net.shard(in_strategy=(dev_mat(*tensor_map),))

    output = allgather_net(y)
    print_layout_info(output, "Output after AllGather")
    return output


def run_scenario_standalone(scenario_name, axis, x, w):
    print(f"\n{'='*80}")
    print(f"Scenario: {scenario_name}")
    print('='*80)

    print_layout_info(x, "Input X")
    print_layout_info(w, "Input W")

    net = SimpleExpandNet(axis=axis)
    output = net(x, w)
    print_layout_info(output, "Output")
    return output


def create_ms_data(layout, local_shape):
    seed = np.random.RandomState(seed=12)
    global_shape = layout.get_global_shape(local_shape)
    global_tensor = Tensor(seed.random(global_shape), ms.float32)
    layout_dict = layout.to_dict()
    layout_tuple = (
        layout_dict["device_matrix"],
        layout_dict["tensor_map"],
        local_shape,
        False, True, False,
        global_shape
    )
    local_tensor = _load_tensor_by_layout(global_tensor, layout_tuple, D.get_rank())
    return global_tensor, local_tensor


def test_expand_dims_1():
    '''
    Feature: Tensor parallel in python shard.
    Description:
        以 8 卡（dp=2, mp=4）运行 ExpandDims(axis=1)：
        输入 x 为 4D，布局 ("dp","None","mp","None")；
        扩维后输出与 w 为 5D，布局 ("dp","None","None","mp","None")。
        检查输出布局存在、全局形状正确，并对比并行/单机数值一致。
    Expectation: Run success.
    '''
    base_device_matrix = (2, 4)
    base_alias_name = ("dp", "mp")
    base_rank_list = list(range(8))

    x_layout4 = Layout(base_device_matrix, base_alias_name, base_rank_list)
    x_layout4 = x_layout4("dp", "None", "mp", "None")

    w_layout5 = Layout(base_device_matrix, base_alias_name, base_rank_list)
    w_layout5 = w_layout5("dp", "None", "None", "mp", "None")

    local_shape_x = (16, 256, 8, 256)
    local_shape_w = (16, 1, 256, 8, 256)

    x_standalone, x_parallel = create_ms_data(x_layout4, local_shape_x)
    w_standalone, w_parallel = create_ms_data(w_layout5, local_shape_w)

    output_parallel = run_scenario_parallel(
        "1. ExpandDims Parallel Op",
        x_layout4, w_layout5,
        axis=1,
        x=x_parallel, w=w_parallel
    )

    output_standalone = run_scenario_standalone(
        "2. ExpandDims Standalone Op",
        axis=1,
        x=x_standalone, w=w_standalone
    )

    output_layout = output_parallel.layout
    assert output_layout is not None
    assert list(output_parallel.shape) == [32, 1, 256, 32, 256]

    assert np.allclose(output_parallel.asnumpy(), output_standalone.asnumpy(), rtol=1e-5, atol=1e-6)


def test_expand_dims_2_invalid_axis():
    '''
    Feature: Tensor parallel in python shard.
    Description:
        对于秩=4 的输入，ExpandDims 的合法 axis 范围为 [-(4+1), 4] = [-5, 4]。
        使用非法 axis=6 期望抛 ValueError。
    Expectation: Raise ValueError.
    '''
    base_device_matrix = (2, 4)  # dp=2, mp=4
    base_alias_name = ("dp", "mp")
    base_rank_list = list(range(8))

    x_layout4 = Layout(base_device_matrix, base_alias_name, base_rank_list)
    x_layout4 = x_layout4("dp", "None", "mp", "None")

    w_layout5 = Layout(base_device_matrix, base_alias_name, base_rank_list)
    w_layout5 = w_layout5("dp", "None", "None", "mp", "None")

    local_shape_x = (16, 256, 8, 256)    
    local_shape_w = (16, 1, 256, 8, 256) 

    _, x_parallel = create_ms_data(x_layout4, local_shape_x)
    _, w_parallel = create_ms_data(w_layout5, local_shape_w)

    with pytest.raises(ValueError):
        _ = run_scenario_parallel(
            "3. ExpandDims Invalid Axis",
            x_layout4, w_layout5,
            axis=6,
            x=x_parallel, w=w_parallel
        ) 