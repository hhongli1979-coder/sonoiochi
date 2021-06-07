import numbers
from functools import wraps
import numpy as np
# from mindspore._c_dataengine import TensorOp, TensorOperation

from mindspore.dataset.core.validator_helpers import check_value, parse_user_args, type_check


def check_magphase(method):
    """Wrapper method to check the parameters of example operation."""

    @wraps(method)
    def new_method(self, *args, **kwargs):
        [power], _ = parse_user_args(method, *args, **kwargs)
        type_check(power, (float, float), "power")

        return method(self, *args, **kwargs)

    return new_method