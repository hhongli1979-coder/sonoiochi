from mindspore._c_expression import Tensor as Tensor_
from mindspore.common import Tensor
from mindspore import log as logger
from mindspore.common._stub_tensor import StubTensor
from mindspore.common import dtype as mstype
from mindspore._checkparam import is_stub_tensor
import types
import traceback
import os
from mindspore.context import get_context

def dryrun_mock(mock_val, *args):
    if os.environ.get('MS_SIMULATION_LEVEL') != None and get_context('mode') == 1:
        return mock_val
    if len(args) == 1:
        if isinstance(args[0], types.MethodType):
            return args[0]()
        return args[0]
    return args[0](*args[1:])

def inject_traceback(method):
    def new_method(*args, **kwargs):
        if os.environ.get('MS_SIMULATION_LEVEL') != None and get_context('mode') == 1:
            stack_str = traceback.format_list(traceback.extract_stack())
            logger.warning("In dryrun mode, you cannot obtain real tensor value, and the traceback is {%s}", stack_str)
        return method(*args, **kwargs)
    return new_method

def no_inject_traceback_for_print(self):
    if is_stub_tensor(self):
        self = self.stub_sync()
    if self.dtype == mstype.type_none:
        return "Unknown Tensor type!"
    if self.has_init:
        self.init_data()
    return str(Tensor_.asnumpy(self))


# for Tensor.__int__/Tensor.__float__/Tensor.__index__/Tensor.item/Tensor.tolist/Tensor.__bool__,
# these func use asnumpy(), no repeat inject_traceback.
Tensor.asnumpy = inject_traceback(Tensor.asnumpy)
Tensor.flush_from_cache = inject_traceback(Tensor.flush_from_cache)
Tensor.is_contiguous = inject_traceback(Tensor.is_contiguous)
StubTensor.asnumpy = inject_traceback(StubTensor.asnumpy)
StubTensor.flush_from_cache = inject_traceback(StubTensor.flush_from_cache)
StubTensor.is_contiguous = inject_traceback(StubTensor.is_contiguous)

Tensor.__str__ = no_inject_traceback_for_print
StubTensor.__str__ = no_inject_traceback_for_print
