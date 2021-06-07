import numbers
from functools import wraps
import numpy as np
# from mindspore._c_dataengine import TensorOp, TensorOperation

from mindspore.dataset.core.validator_helpers import check_value, parse_user_args, type_check


def check_magphase(method):
    """Wrapper method to check the parameters of example operation."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
<<<<<<< HEAD
        [power], _ = parse_user_args(method, *args, **kwargs)
        type_check(power, (float, float), "power")
=======
        # [arg1, arg2], _ = parse_user_args(method, *args, **kwargs)
        [power], _ = parse_user_args(method, *args, **kwargs)
        # 进行一些校验工作
        type_check(power, (float, float), "power")
        # check_value(power, (1, 2))
>>>>>>> 9e0e6d644e552e076a24811146618f90cbce9ca6

        return method(self, *args, **kwargs)

    return new_method