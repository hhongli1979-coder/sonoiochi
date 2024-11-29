from mindspore._c_expression import Tensor as Tensor_
from mindspore.common import Tensor
from mindspore import log as logger
from mindspore.common._stub_tensor import StubTensor
from mindspore.common import dtype as mstype
from mindspore._checkparam import is_stub_tensor
import types
import traceback
import os

def set_simulation():
    os.environ["MS_SIMULATION_LEVEL"] = "1"

def mock(mock_val, *args):
    if os.environ.get('MS_SIMULATION_LEVEL') != None:
        return mock_val
    if len(args) == 1:
        if isinstance(args[0], types.MethodType):
            return args[0]()
        return args[0]
    return args[0](*args[1:])
class TraceBack():
    def __init__(self):
        self.stack_str_set = set()
    def inject(self, method):
        def new_method(*args, **kwargs):
            if os.environ.get('MS_SIMULATION_LEVEL') != None:
                stack_list = traceback.format_list(traceback.extract_stack())
                stack_str = "".join(stack_list)
                if "Parameter" not in stack_str and stack_str not in self.stack_str_set:
                    self.stack_str_set.add(stack_str)
                    logger.warning("In dryrun mode, you cannot obtain real tensor value, and the traceback is {%s}",
                                   stack_list)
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
obj = TraceBack()
Tensor.asnumpy = obj.inject(Tensor.asnumpy)
StubTensor.asnumpy = obj.inject(StubTensor.asnumpy)

Tensor.__str__ = no_inject_traceback_for_print
StubTensor.__str__ = no_inject_traceback_for_print
