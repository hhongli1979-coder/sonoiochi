import types
import warnings
from mindspore._c_expression import MindSporeJit_Enable, MindSporeJit_Disable, MindSporeJit_ShouldCompile, TestGraphIRCodeGen
from copy import deepcopy
import inspect

GraphJit_config_Default = {
    # replace call nn.Cell with call nn.Cell.construct
    # inline call nn.Cell if True
    "replace_nncell_by_construct" : False,
    # print the bytecode or information of each graph after all passes(e.g. DFG, CodeGen)
    "print_after_all"             : False,
    # print the traceback for a @Graphjit decorated function
    "print_tb"                    : False,
    "print_last_frame_if_break_graph" : False,
    "print_bb"                    : False,
    "print_cfg"                   : False,
    # interpret new bytecode if True, not compile
    "interpret_mode"                : False,
    # not inline any function if True
    "not_inline_any_function"       : False,
    # capture mindspore support operaions to build new function to compile
    # reshape bytecodes if True
    "graph_break_at_unsupported_operations" : True,
    # guard control option
    "enable_guard" : True,
    "specialize_int_float" : True,
    "specialize_tensor" : False,
    "guard_subroutine" : False,
    "print_guard" : False,
    "auto_clean_cache" : False,
    "prune_case" : True,
    "loop_unrolling" : True,
    "infer_primitive" : True,
    "test_graph_code_gen" : False,
    # inilne whitelist, only inline the function of the list,
    # default 'mindspore', the top module of @GraphJit decorated function
    "allowed_inline_modules" : ["mindspore"],
    "MAX_INLINE_DEPTH" : 10,
    "MAX_PRUNE_CASE" : -1,
    "MAX_LOOP_UNROLLING" : 30,
    "INFER_PRIMITIVE_MASK" : 7,
    "INFER_PRIMITIVE_MAX" : 0
}

UNSUPPORTED_CODE_TYPE = (inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR | inspect.CO_ITERABLE_COROUTINE)

MindSporeJit_Enable()

def GraphJit(fn=None, **kwvargs):
    tag = None
    for k, v in kwvargs.items():
        if k == "config":
            tag = v

    def tag_func(fn):
        # check options
        config = deepcopy(GraphJit_config_Default)
        if type(tag) == dict:
            for k, v in tag.items():
                if GraphJit_config_Default.get(k) == None:
                    raise Exception("unkonw options {}".format(k))
                if k == "allowed_inline_modules":
                    v.extend(GraphJit_config_Default[k])
            config.update(tag)

        if config["test_graph_code_gen"]:
            return TestGraphIRCodeGen(fn)

        funcObj = None
        if isinstance(fn, (types.FunctionType, types.MethodType)):
            funcObj = fn
        elif isinstance(fn, type):
            funcObj = fn.__call__
        else:
            warnings.warn('unkonw function {}'.format(fn))
            return fn

        top_module = fn.__module__.split('.')[0]
        config["allowed_inline_modules"].append(top_module)

        # cpython use this flag mark the optimization that replace
        # variable name dictionary with fast local (PyFrameObject->f_localsplus)
        # GraphJit depends on fast local
        assert funcObj.__code__.co_flags & inspect.CO_OPTIMIZED

        # generator, coroutine, awaitable and a function that return them is unsupported
        if (funcObj.__code__.co_flags & UNSUPPORTED_CODE_TYPE):
            raise RuntimeError('{}. generator, coroutine, awaitable function is unsupported'.format(fn))

        if (False == MindSporeJit_ShouldCompile(funcObj, config)):
            raise RuntimeError('add fn {} to compile faild '.format(fn))

        return fn

    if fn != None:
        assert callable(fn)
        return tag_func(fn)
    return tag_func

__all__ = [
    "GraphJit"
]
