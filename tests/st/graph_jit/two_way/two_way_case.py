import numpy as onp
import mindspore.nn as nn
from mindspore import context, Tensor, jit
from mindspore.common import Parameter, Tensor, dtype


def match_array(actual, expected, error=0, err_msg=''):
    if isinstance(actual, int):
        actual = onp.asarray(actual)

    if isinstance(expected, (int, tuple)):
        expected = onp.asarray(expected)

    if isinstance(actual, Tensor):
        actual = actual.asnumpy()

    if isinstance(expected, Tensor):
        expected = expected.asnumpy()

    if error > 0:
        onp.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


num_channel, c_in_shape = 1, 1
# for this net tensor dim should be 4
input_shape = (4, c_in_shape, 8, 8)

relu = nn.ReLU()
max_pool2d = nn.MaxPool2d(kernel_size=1, stride=1)
onp.random.seed(0)
weight = Tensor(onp.random.randn(*input_shape), dtype.float32)
onp.random.seed(0)
bias = Tensor(onp.random.randn(*input_shape), dtype.float32)
zero_array = Tensor(onp.zeros(input_shape))

# condition2 call function


def weight_funtion(x, y=zero_array, use_y=True):
    w = Parameter(weight, name='w')
    b = Parameter(bias, name='b')
    if use_y:
        out = w * x + b + y
    else:
        out = w * x
    return out

# condition1 call function


@jit(mode="PIJit")
def weight_funtion_jit(x, y=zero_array, use_y=True):
    w = Parameter(weight, name='w')
    b = Parameter(bias, name='b')
    if use_y:
        out = w * x + b + y
    else:
        out = w * x
    return out


def two_way_test_native(x, y, is_max=True, use_y=True):
    """
    two way native test

    Args:
        x: input Tensor.
        y: input Tensor.
        is_max: control whether call MaxPool to trager break graph
        use_y: control whether use y's default parameter

    Returns:
        Tensor, output tensor
    """
    net = weight_funtion
    x = relu(x)
    if is_max:
        x = max_pool2d(x)

    x = net(x, y, use_y)

    x = relu(x)
    if is_max:
        x = max_pool2d(x)

    x = net(x, y, use_y)

    return x

# condition1


def two_way_test_condition1(x, y, is_max=True, use_y=True):
    """
    two way condition1 test

    Args:
        x: input Tensor.
        y: input Tensor.
        is_max: control whether call MaxPool to trager break graph
        use_y: control whether use y's default parameter

    Returns:
        Tensor, output tensor
    """

    net_jit = weight_funtion_jit
    x = relu(x)
    if is_max:
        x = max_pool2d(x)

    x = net_jit(x, y, use_y)

    x = relu(x)
    if is_max:
        x = max_pool2d(x)

    x = net_jit(x, y, use_y)
    return x

# condition2


@jit(mode="PIJit")
def two_way_test_condition2(x, y, is_max=True, use_y=True):
    """
    two way condition2 test

    Args:
        x: input Tensor.
        y: input Tensor.
        is_max: control whether call MaxPool to trager break graph
        use_y: control whether use y's default parameter

    Returns:
        Tensor, output tensor
    """
    net = weight_funtion
    x = relu(x)
    if is_max:
        x = max_pool2d(x)

    x = net(x, y, use_y)

    x = relu(x)
    if is_max:
        x = max_pool2d(x)

    x = net(x, y, use_y)

    return x


def result_match(mode, native_func, jit_func, test_name, is_max, use_y):
    x = Tensor(onp.random.randn(*input_shape), dtype.float32)
    y = Tensor(onp.random.randn(*input_shape), dtype.float32)
    context.set_context(mode=mode)
    onp.random.seed(0)
    native_out = native_func(x, y, is_max, use_y)
    onp.random.seed(0)
    jit_out = jit_func(x, y, is_max, use_y)
    match_array(native_out, jit_out)
    print(test_name + " result match successful")


    # 1. For this test condition1 means class two_way_test_condition1 call weight_funtion_jit which has annotation "jit(toy_example, mode=\"PIJit\",...)".
    # 2. Condition2 means class two_way_test_condition2 gets annotation "jit(toy_example, mode=\"PIJit\",...)", then calls weight_funtion.
    # 3. two_way_test_native means code run with Interpreter, the main using is to compare the results
    #    and verify the correctness.
if __name__ == "__main__":
    # graph model
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_graph_test", is_max=True, use_y=True)
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_graph_test", is_max=True, use_y=False)
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_graph_test", is_max=True, use_y=True)
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_graph_test", is_max=True, use_y=False)
    # pynative model
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_pynative_test", is_max=True, use_y=True)
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_pynative_test", is_max=True, use_y=False)
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_pynative_test", is_max=True, use_y=True)
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_pynative_test", is_max=True, use_y=False)
    # graph model break
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_graph_break_test", is_max=False, use_y=True)
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_graph_break_test", is_max=False, use_y=False)
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_graph_break_test", is_max=False, use_y=True)
    result_match(context.GRAPH_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_graph_break_test", is_max=False, use_y=False)
    # pynative model break
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_pynative_break_test", is_max=False, use_y=True)
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition1,
                 "condition1_pynative_break_test", is_max=False, use_y=False)
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_pynative_break_test", is_max=False, use_y=True)
    result_match(context.PYNATIVE_MODE, two_way_test_native, two_way_test_condition2,
                 "condition2_pynative_break_test", is_max=False, use_y=False)
