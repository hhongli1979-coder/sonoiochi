# Copyright 2024 Huawei Technologies Co., Ltd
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
# pylint: disable=R1705
import os
import glob
from collections import OrderedDict
import mindspore as ms
from mindspore import context
import mindspore.nn as nn
import mindspore.ops as ops
from tests.mark_utils import arg_mark

context.set_context(mode=context.GRAPH_MODE)

SAVE_NAME_MARK = "_TS_SAVE_NAME:"
current_dir = os.getcwd()

def _npy_save_ops(file, data):
    if isinstance(data, ms.Tensor):
        if data.dtype == ms.bfloat16:
            data = data.float()
        ms.ops.TensorDump()(file, data)
    else:
        raise TypeError(f"For 'ts.save', the type of argument 'data' must be mindspore.Tensor or torch.tensor, "
                        f"but got {type(data)}")


def _npy_save(item_name, data, suffix, path):
    if isinstance(data, (list, tuple, dict, OrderedDict)):
        for key, val in _iterate_items(data):
            _npy_save(f"{item_name}.{key}", val, suffix, path)
    else:
        if data is None:
            return
        if suffix:
            item_name = f"{item_name}_{suffix}"
        _npy_save_ops(f"{path}{item_name}", data)


def _check_path_type(file):
    if isinstance(file, str):
        return True
    raise TypeError(f"For 'ts.save', the type of argument 'file' must be str, but got {type(file)}")


def _split_path_and_name(file, sep=os.sep):
    if file[-1] == sep:
        raise ValueError(
            f"For 'ts.save', the type of argument 'file' must be a valid filename, but got {file}")
    path, name = "", ""
    for c in file:
        if c == sep:
            path = path + name + sep
            name = ""
        else:
            name += c
    return path, name


def _remove_npy_extension(file_name):
    has_extension = False
    extension = ""
    file_name_without_extension = ""

    for char in file_name:
        if char == ".":
            file_name_without_extension += extension
            has_extension = True
            extension = "."
        elif has_extension:
            extension += char
        else:
            file_name_without_extension += char

    if extension == ".npy":
        return file_name_without_extension
    return file_name


def _handle_path(file):
    if file:
        _check_path_type(file)
        path, name = _split_path_and_name(file)
        name = _remove_npy_extension(name)
    else:
        path, name = "", ""
    return path, name


def _iterate_items(data):
    if isinstance(data, (dict, OrderedDict)): # pylint: disable=R1705
        return data.items()
    elif isinstance(data, (list, tuple)):
        return enumerate(data)
    raise TypeError("Unsupported data type")


def _print_save(item_name, data, suffix, path=None):
    if isinstance(data, (list, tuple, dict, OrderedDict)):
        for key, val in _iterate_items(data):
            _print_save(f"{item_name}.{key}", val, suffix, path)
    else:
        if data is None:
            return
        if suffix:
            item_name = f"{item_name}_{suffix}"
        format_name = f"{SAVE_NAME_MARK}{item_name}"
        print(format_name, data)


class _SaveBase:
    def __init__(self, file):
        super(_SaveBase, self).__init__()
        path, name = _handle_path(file)
        self.path = path
        self.name = name
        self.save_func = {'npy': _npy_save, 'print': _print_save}

    def get_save_func(self, mode):
        return self.save_func[mode]


@ms.jit_class
class _SaveCell(_SaveBase):
    def __call__(self, data, suffix, output_mode):
        self.get_save_func(output_mode)(self.name, data, suffix, self.path)


def _check_save_mode(mode, func_name):
    save_mode = ['npy', 'print']
    if mode not in save_mode:
        raise ValueError(f'Fot {func_name}, the output_mode must in {save_mode}, but got output_mode is {mode}.')


def save(file, data, suffix=None, output_mode="npy"):
    """
    save tensor.
    """
    _check_save_mode(output_mode, "save")
    _SaveCell(file)(data, suffix, output_mode)


class Net(nn.Cell):
    def __init__(self):
        super(Net, self).__init__()
        self.matmul = ops.MatMul()
        self.dump = ops.TensorDump()

    def construct(self, x, y):
        save("input_x", x)
        out = self.matmul(x, y)
        return out

    def bprop(self, x, y, out, dout):
        save("save_x", x)
        dx = x + 1
        dx = ops.depend(dx, save("save_dx", dx))
        self.dump("dx", dx)
        dy = y + 1
        return dx, dy

class GradNet(nn.Cell):
    def __init__(self, net):
        super(GradNet, self).__init__()
        self.net = net
        self.grad_op = ops.GradOperation(get_all=True)

    def construct(self, x, y):
        gradient_function = self.grad_op(self.net)
        return gradient_function(x, y)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_bprop_tensor_dump():
    """
    Feature: Side effect feature.
    Description: Side effect feature.
    Expectation: No exception.
    """
    x = ms.Tensor([[0.5, 0.6, 0.4], [1.2, 1.3, 1.1]], dtype=ms.float32)
    y = ms.Tensor([[0.01, 0.3, 1.1], [0.1, 0.2, 1.3], [2.1, 1.2, 3.3]], dtype=ms.float32)
    out = GradNet(Net())(x, y)
    print(out)
    files = glob.glob(os.path.join(current_dir, "*.npy"))
    num_files = len(files)
    assert num_files == 4
