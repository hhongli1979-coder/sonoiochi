from run_cross_file_inline_func import inlinef
from mindspore._c_expression import MindSporeJit_Enable, MindSporeJit_Disable
from mindspore import jit, GraphJit

conf = {
    "print_after_all"             : False,
    "interpret_mode"              : True,
    "allowed_inline_modules" : ["mindspore", "run_cross_file_inline_func"],
    "MAX_INLINE_DEPTH" : 10,
}

g = "yyyyy"
@GraphJit(config=conf)
def cross_inline_make_func_test(a=True):
    inner = inlinef()
    iinner = inlinef()()
    if a:
        return iinner(), g, inner()
    return g

def test_cross_file_inline_make_func():
    global g
    MindSporeJit_Enable()
    xxxx1, yyyy1, func1 = cross_inline_make_func_test()
    MindSporeJit_Disable()
    xxxx2, yyyy2, func2 = cross_inline_make_func_test()
    assert xxxx1 == xxxx2 and func1() == func2() and yyyy1 == yyyy2
