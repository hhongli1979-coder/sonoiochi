from mindspore._c_expression import MindSporeJit_Enable, MindSporeJit_Disable
from mindspore import ops, numpy, Tensor
from mindspore.nn import Cell
from mindspore import jit, GraphJit
import numpy as onp
import pytest


def match_array(actual, expected, error=0, err_msg=''):
    if isinstance(actual, int):
        actual = onp.asarray(actual)
    if isinstance(actual, Tensor):
        actual = actual.asnumpy()
    if isinstance(expected, (int, tuple)):
        expected = onp.asarray(expected)
    if isinstance(expected, Tensor):
        expected = expected.asnumpy()
    if error > 0:
        onp.testing.assert_almost_equal(
            actual, expected, decimal=error, err_msg=err_msg)
    else:
        onp.testing.assert_equal(actual, expected, err_msg=err_msg)


GraphJit_config = {
    "replace_nncell_by_construct": True,
    "interpret_captured_code": True,
    "loop_unrolling": False,
    "MAX_INLINE_DEPTH": 99
}


def kwf(*vargs, p=-1, **kwvargs):
    return (p, vargs, kwvargs)


def kwf2(a, b):
    return (a, b)


def kwf3(a, b=21):
    return (a, b)


@GraphJit(config=GraphJit_config)
def kw_inline_test():
    return kwf(1), kwf(1, 2), kwf(1, 2, a=3), kwf(p=1, a=3), kwf(p=1), kwf(a=1), kwf2(a=1, b=2), kwf3(a=1)


@GraphJit(config=GraphJit_config)
def cell_free_test(a=1):
    def inner(b):
        def iiner(c):
            return c + b
        b = a + b
        print("----break----")
        return (b, iiner(b))
    c = inner
    res1 = c(1)
    print("----break----")
    a = 2
    res2 = c(1)
    return (res1, res2)


@GraphJit(config=GraphJit_config)
def branch_test(a=None, b=None, use_default=True):
    x = None
    if use_default:
        x = " x"
    else:
        if isinstance(a, int):
            x = " a"
        elif isinstance(b, int):
            x = " b"
    return x


@GraphJit(config=GraphJit_config)
def loop_test(a, res):
    for i in range(1):
        res += 1
    while a > 0:
        for i in range(1):
            res += i
        a = a - 1
    for i in range(1):
        res += 1
    return res


def toy_example(a, b):
    x = a / ops.abs(a) + 1
    if b.sum() < 0:
        b = b * -1
    return x * b

# side effect tests


def f1(a):
    if a != int:
        return callable
    return a


def f2(a):
    return f1(a)(f1(2)(a))


@GraphJit(config=GraphJit_config)
def stack_restore_test(a):
    def f3():
        nonlocal a
        a = 2
        return a
    return (f2(a), f2(f3() + f2(a)))


class UserDefineObject(Cell):
    def __init__(self):
        super(UserDefineObject, self).__init__()
        self.some_attr = 1

    def __enter__(self):
        self.enter_set = True

    def __exit__(self, *varg):
        self.exit_set = True

    def construct(self, x):
        return x


obj = None


@GraphJit(config=GraphJit_config)
def store_attr_test(a, attr):
    global obj
    support_operation = obj.some_attr
    a.some_attr = attr
    return support_operation


def try_catch_block_test(x):
    try:
        with open(x) as f:
            pass
    except FileNotFoundError:
        print("fail")
    finally:
        y = "<<<<<<<<<<<<<<<<<<<<<<<"
        f = None
    return x, y, f


@GraphJit(config=GraphJit_config)
def with_block_test(o, u):
    x = 1
    y = None  # must be define before use, see issue87
    with o:
        o.res = "yes"
        y = 2
    z = 3
    return x, y, z, u

# NOTE: not implement globals side effect
# same_name = "right global"
# from cross_file_globals_test import modify_global
# def store_global_test():
#     global same_name
#     g1 = modify_global()
#     g2 = same_name
#     same_name = "some info"
#     return (g1, (g2, same_name))


def test_kw_inline():
    MindSporeJit_Disable()
    a = kw_inline_test()
    MindSporeJit_Enable()
    b = kw_inline_test()
    assert a == b


def test_cell_free():
    MindSporeJit_Enable()
    res2 = cell_free_test()
    MindSporeJit_Disable()
    res1 = cell_free_test()
    assert res1 == res2


def test_branch():
    MindSporeJit_Enable()
    r1 = branch_test()
    r2 = branch_test(a=1, use_default=False)
    r3 = branch_test(b=1, use_default=False)
    r4 = branch_test(use_default=False)
    assert r1 == " x"
    assert r2 == " a"
    assert r3 == " b"
    assert r4 is None


@pytest.mark.parametrize('a', [1])
def test_break_at_loop(a):
    MindSporeJit_Enable()
    r1 = loop_test(a, 0)
    MindSporeJit_Disable()
    r2 = loop_test(a, 0)
    assert r1 == r2


@pytest.mark.parametrize('a', [numpy.rand(10)])
@pytest.mark.parametrize('b', [numpy.rand(10)])
def test_toy_example(a, b):
    MindSporeJit_Enable()
    r1 = GraphJit(toy_example, config=GraphJit_config)(a, b)
    MindSporeJit_Disable()
    r2 = jit(toy_example)(a, b)
    match_array(r1, r2)


@pytest.mark.parametrize('param', [int, 1, print])
def test_stack_restore(param):
    MindSporeJit_Enable()
    res2 = stack_restore_test(param)
    MindSporeJit_Disable()
    res1 = stack_restore_test(param)
    assert res1 == res2


obj = None


@pytest.mark.parametrize('attr', ["correct attr"])
def test_store_att(attr):
    global obj
    MindSporeJit_Enable()
    obj = UserDefineObject()
    excepted = obj.some_attr
    res = store_attr_test(obj, attr)
    assert res == excepted
    assert obj.some_attr == attr


@pytest.mark.parametrize('file', [__file__, "error file"])
def test_try_block(file):
    MindSporeJit_Enable()
    a = try_catch_block_test(file)
    MindSporeJit_Disable()
    b = try_catch_block_test(file)
    assert a == b


@pytest.mark.parametrize('attr', [__file__, "error file"])
def test_with_block(attr):
    o1 = UserDefineObject()
    o2 = UserDefineObject()
    MindSporeJit_Enable()
    r1 = with_block_test(o1, 4)
    r1 = (r1, o1.res, o1.enter_set, o1.exit_set)
    MindSporeJit_Disable()
    r2 = with_block_test(o2, 4)
    r2 = (r2, o2.res, o2.enter_set, o2.exit_set)
    assert r1 == r2


@GraphJit(config=GraphJit_config)
def unpack_test(c):
    i1, i2 = c
    *self, = c
    return i1, i2, self


@pytest.mark.parametrize('c', [(1, 2), [1, 2], "12", {'a': 1, 'b': 2}, Tensor([[1], [2]])])
def test_unpack(c):
    MindSporeJit_Enable()
    r1 = unpack_test(c)
    MindSporeJit_Disable()
    r2 = unpack_test(c)
    assert r1 == r2


@GraphJit(config=GraphJit_config)
def unpack_test2(a, b, c):
    a = a, b, c
    c, e, *b = a
    *c, e = a
    a, d, e = a
    return {'a': a, 'b': b, 'c': c, 'd': d, 'e': e}


def test_unpack2():
    MindSporeJit_Enable()
    r1 = unpack_test2(1, 2, 3)
    MindSporeJit_Disable()
    r2 = unpack_test2(1, 2, 3)
    assert r1 == r2
