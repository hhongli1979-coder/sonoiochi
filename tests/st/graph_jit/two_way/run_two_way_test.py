from two_way_case import result_match, two_way_test_condition1, two_way_test_condition2, two_way_test_native
import pytest
from mindspore import context

# 1. For this test condition1 means class two_way_test_condition1 call weight_funtion_jit which has annotation "jit(toy_example, mode=\"PIJit\",...)".
# 2. Condition2 means class two_way_test_condition2 gets annotation "jit(toy_example, mode=\"PIJit\",...)", then calls weight_funtion.
# 3. Two_way_test_native means code run with Interpreter, the main using is to compare the results
#    and verify the correctness.
# 4. Details see two_way_case.py file.


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_condition1_graph1(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition1,
              "condition1_graph_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_condition1_graph2(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition1,
              "condition1_graph_test2", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_condition2_graph1(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition2,
              "condition2_graph_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_condition2_graph2(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition2,
              "condition2_graph_test2", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_condition1_pynative1(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition1,
              "condition1_pynative_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_condition1_pynative2(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition1,
              "condition1_pynative_test2", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_condition2_pynative1(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition2,
              "condition2_pynative_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [True])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_condition2_pynative2(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition2,
              "condition2_pynative_test2", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_break_condition1_graph1(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition1,
              "condition1_graph_break_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_break_condition1_graph2(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition1,
              "condition1_graph_break_test2", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_break_condition2_graph1(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition2,
              "condition2_graph_break_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_break_condition2_graph2(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in GRAPH_MODE mode
    Expectation: the result match native function
    """
    test_func(context.GRAPH_MODE, func_native, func_condition2,
              "condition2_graph_break_test2", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_break_condition1_pynative1(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition1,
              "condition1_pynative_break_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition1', [two_way_test_condition1])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_break_condition1_pynative2(test_func, func_native, func_condition1, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition1 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition1,
              "condition1_pynative_break_test2", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [True])
def test_two_way_break_condition2_pynative1(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition2,
              "condition2_pynative_break_test1", is_max=is_max, use_y=use_y)


@pytest.mark.level2
@pytest.mark.platform_x86_gpu_training
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('test_func', [result_match])
@pytest.mark.parametrize('func_native', [two_way_test_native])
@pytest.mark.parametrize('func_condition2', [two_way_test_condition2])
@pytest.mark.parametrize('is_max', [False])
@pytest.mark.parametrize('use_y', [False])
def test_two_way_break_condition2_pynative2(test_func, func_native, func_condition2, is_max, use_y):
    """
    Feature: ALL TO ALL
    Description: test two way case with condition2 in PYNATIVE mode
    Expectation: the result match native function
    """
    test_func(context.PYNATIVE_MODE, func_native, func_condition2,
              "condition2_pynative_break_test2", is_max=is_max, use_y=use_y)
