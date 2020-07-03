# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""
General Validators.
"""
import inspect

# POS_INT_MIN is used to limit values from starting from 0
POS_INT_MIN = 1
UINT8_MAX = 255
UINT8_MIN = 0
UINT32_MAX = 4294967295
UINT32_MIN = 0
UINT64_MAX = 18446744073709551615
UINT64_MIN = 0
INT32_MAX = 2147483647
INT32_MIN = -2147483648
INT64_MAX = 9223372036854775807
INT64_MIN = -9223372036854775808
FLOAT_MAX_INTEGER = 16777216
FLOAT_MIN_INTEGER = -16777216
DOUBLE_MAX_INTEGER = 9007199254740992
DOUBLE_MIN_INTEGER = -9007199254740992


def check_value(value, valid_range):
    if value < valid_range[0] or value > valid_range[1]:
        raise ValueError("Input is not within the required range.")


def check_range(values, valid_range):
    if not valid_range[0] <= values[0] <= values[1] <= valid_range[1]:
        raise ValueError("Input range is not valid.")


def check_positive(value):
    if value <= 0:
        raise ValueError("Input must be greater than 0.")


def check_positive_float(value, valid_max=None):
    if value <= 0 or not isinstance(value, float) or (valid_max is not None and value > valid_max):
        if valid_max is None:
            raise ValueError("Input need to be a valid positive float.")
        raise ValueError("Input need to be between 0 and {}.".format(valid_max))


def check_2tuple(value):
    if not (isinstance(value, tuple) and len(value) == 2):
        raise ValueError("Value needs to be a 2-tuple.")


def check_uint8(value):
    type_check(value, (int,), "value")
    check_value(value, [UINT8_MIN, UINT8_MAX])


def check_uint32(value):
    type_check(value, (int,), "value")
    check_value(value, [UINT32_MIN, UINT32_MAX])


def check_pos_int32(value):
    """Checks for int values starting from 1"""
    type_check(value, (int,), "value")
    check_value(value, [POS_INT_MIN, INT32_MAX])


def check_uint64(value):
    type_check(value, (int,), "value")
    check_value(value, [UINT64_MIN, UINT64_MAX])


def check_pos_int64(value):
    type_check(value, (int,), "value")
    check_value(value, [UINT64_MIN, INT64_MAX])


def check_pos_float32(value):
    check_value(value, [UINT32_MIN, FLOAT_MAX_INTEGER])


def check_pos_float64(value):
    check_value(value, [UINT64_MIN, DOUBLE_MAX_INTEGER])


def parse_user_args(method, *args, **kwargs):
    """
    Parse user arguments in a function

    Args:
        method (method): a callable function
        *args: user passed args
        **kwargs: user passed kwargs

    Returns:
        user_filled_args (list): values of what the user passed in for the arguments,
        ba.arguments (Ordered Dict): ordered dict of parameter and argument for what the user has passed.
    """
    sig = inspect.signature(method)
    ba = sig.bind(method, *args, **kwargs)
    ba.apply_defaults()
    params = list(sig.parameters.keys())[1:]
    user_filled_args = [ba.arguments.get(arg_value) for arg_value in params]
    return user_filled_args, ba.arguments


def type_check_list(args, types, arg_names):
    """
    Check the type of each parameter in the list

    Args:
        args (list, tuple): a list or tuple of any variable
        types (tuple): tuple of all valid types for arg
        arg_names (list, tuple of str): the names of args

    Returns:
        Exception: when the type is not correct, otherwise nothing
    """
    type_check(args, (list, tuple,), arg_names)
    if len(args) != len(arg_names):
        raise ValueError("List of arguments is not the same length as argument_names.")
    for arg, arg_name in zip(args, arg_names):
        type_check(arg, types, arg_name)


def type_check(arg, types, arg_name):
    """
    Check the type of the parameter

    Args:
        arg : any variable
        types (tuple): tuple of all valid types for arg
        arg_name (str): the name of arg

    Returns:
        Exception: when the type is not correct, otherwise nothing
    """
    # handle special case of booleans being a subclass of ints
    if int in types and bool not in types:
        if isinstance(arg, bool):
            raise TypeError("Argument {0} with value {1} is not of type {2}.".format(arg_name, arg, types))
    if not isinstance(arg, types):
        raise TypeError("Argument {0} with value {1} is not of type {2}.".format(arg_name, arg, types))
