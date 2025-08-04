# Copyright 2025 Huawei Technologies Co., Ltd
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
# ============================================================================

import os
import numpy as np
import mindspore
import mindspore.ops as ops
import mindspore.context as context
from mindspore import mint
from mindspore import Tensor, Parameter

np.random.seed(1)
context.set_context(mode=context.PYNATIVE_MODE)
enable_dvm = os.environ.get("MS_DEV_LAZY_FUSION_FLAGS", "").find("--opt_level=1") != -1


def gen_flag(*args):
    lst = []
    for arg in args:
        if isinstance(arg, (list, tuple)):
            s = "_".join(str(a) for a in arg)
        else:
            s = str(arg)
        lst.append(s)
    flag = "_".join(lst)
    return flag


def trans_data_type(data_type):
    type_map = {
        "float32": [np.float32, mindspore.float32],
        "float16": [np.float16, mindspore.float16],
        "bfloat16": [np.float32, mindspore.bfloat16],
        "int32": [np.int32, mindspore.int32],
        "int8": [np.int8, mindspore.int8],
        "bool": [np.bool_, mindspore.bool_],
    }
    return type_map[data_type]


def gen_input(shape, data_type, is_positive=False, data_range=1.0):
    np_type, ms_type = trans_data_type(data_type)
    if data_type.startswith("int"):
        x = np.random.randint(-100, 100, size=shape).astype(np_type)
        if is_positive:
            x = np.abs(x) + 1
    elif data_type == "bool":
        if is_positive:
            x = np.full(shape, True, dtype=np_type)
        else:
            x = np.random.randint(2, size=shape).astype(np_type)
    else:
        x = np.random.normal(0, data_range, shape).astype(np_type)
        if is_positive:
            x = np.abs(x) + 0.01
    x_ms = Tensor(x, ms_type)
    return x_ms


def get_func_name(func):
    func_name = func.__name__ if hasattr(func, "__name__") else type(func).__name__
    return func_name


def compare_outputs(flag, outputs, cmp_precision=0.0):
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]
    else:
        outputs = list(outputs)
    for i, output in enumerate(outputs):
        if output is None:
            continue
        output = output.float().asnumpy() if output.dtype == mindspore.bfloat16 else output.asnumpy()
        output_name = "./output_data/{}_output_{}.npy".format(flag, i)
        if enable_dvm:
            expect = np.load(output_name)
            if output.dtype != expect.dtype:
                raise RuntimeError("{} outputs[{}]: {} vs {}".format(flag, i, expect.dtype, output.dtype))
            if output.shape != expect.shape:
                raise RuntimeError("{} outputs[{}]: {} vs {}".format(flag, i, expect.shape, output.shape))
            if not np.allclose(expect, output, cmp_precision, cmp_precision, equal_nan=True):
                raise RuntimeError("{} outputs[{}]: precision error! cmp_precision: {}".format(flag, i, cmp_precision))
        else:
            np.save(output_name, output)


def test_concat():
    def _run(split_axis, split_num, concat_axis):
        flag = gen_flag("concat", split_axis, split_num, concat_axis)
        y0 = ops.auto_generate.Split(split_axis, split_num)(x0)
        y1 = ops.auto_generate.Concat(concat_axis)(y0)
        compare_outputs(flag, y1)

    x = np.random.normal(0, 1, (4, 124, 80)).astype(np.float32)
    x0 = Tensor(x)

    _run(2, 8, 0)
    _run(2, 8, -3)
    _run(2, 8, 1)


def test_cast():
    def _run(src_type, dst_type):
        flag = gen_flag("cast", src_type, dst_type)
        _, ms_dst_type = trans_data_type(dst_type)
        x0 = gen_input((10, 80), src_type)
        y0 = ops.cast(x0, ms_dst_type)
        compare_outputs(flag, y0)

    for d1 in ["float32", "float16", "bfloat16", "int32", "bool"]:
        for d2 in ["float32", "float16", "bfloat16", "int32", "bool"]:
            _run(d1, d2)


def test_unary():
    def _run(func, data_type):
        flag = gen_flag(get_func_name(func), data_type)
        x0 = gen_input((10, 80), data_type)
        y0 = func(x0)
        compare_outputs(flag, y0)

    for item in [[ops.abs, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.neg, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.exp, ["float32", "float16", "bfloat16"]],
                 [ops.sqrt, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.reciprocal, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.round, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.ceil, ["float32", "float16", "bfloat16"]],
                 [ops.floor, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.trunc, ["float32", "float16", "bfloat16"]],
                 [ops.logical_not, ["float32", "float16", "bfloat16", "int32", "bool"]],
                 [ops.sigmoid, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.silu, ["float32", "float16", "bfloat16"]],
                 [ops.gelu, ["float32", "float16", "bfloat16"]],
                 [ops.relu, ["float32", "float16", "bfloat16", "int32"]]]:
        for d in item[-1]:
            _run(item[0], d)


def test_isfinite():
    def _run(data_type):
        flag = gen_flag("isfinite", data_type)
        _, ms_type = trans_data_type(data_type)
        x0 = Tensor(x, ms_type)
        y0 = ops.isfinite(x0)
        compare_outputs(flag, y0)

    x = np.array([1.0, 2.0, np.inf, 2.1, -np.inf, 0.0, np.nan]).astype(np.float32)

    _run("float32")
    _run("float16")
    _run("bfloat16")


def test_binary():
    def _run(func, data_type):
        flag = gen_flag(get_func_name(func), data_type)
        x0 = gen_input((10, 80), data_type)
        x1 = gen_input((10, 1), data_type)
        y0 = func(x0, x1)
        compare_outputs(flag, y0)

    for item in [[ops.equal, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.not_equal, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.greater, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.greater_equal, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.less, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.less_equal, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.add, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.mul, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.sub, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.div, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.pow, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.maximum, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.minimum, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.logical_and, ["float32", "float16", "bfloat16", "int32", "bool"]],
                 [ops.logical_or, ["float32", "float16", "bfloat16", "int32", "bool"]]]:
        for d in item[-1]:
            _run(item[0], d)


def test_grad_op():
    def _run(func, input_num, data_type):
        flag = gen_flag(get_func_name(func), data_type)
        inputs = [gen_input((10, 80), data_type) for _ in range(input_num)]
        y0 = func(*inputs)
        compare_outputs(flag, y0, 1e-4)

    for item in [[ops.auto_generate.SigmoidGrad, 2, ["float32", "float16", "bfloat16"]],
                 [ops.auto_generate.SiLUGrad, 2, ["float32", "float16", "bfloat16"]],
                 [ops.auto_generate.GeLUGrad, 3, ["float32", "float16", "bfloat16"]],
                 ]:
        for d in item[-1]:
            _run(item[0], item[1], d)


def test_tile():
    def _run(data_type, dims):
        flag = gen_flag("tile", data_type, dims)
        x0 = gen_input((1, 512), data_type)
        y0 = ops.Tile()(x0, dims)
        compare_outputs(flag, y0)

    for t in ["float32", "float16", "bfloat16", "int32"]:
        for d in [(1, 1), (1, 2), (2, 1), (2, 4)]:
            _run(t, d)


def test_sum_ext():
    def _run(dims, keepdim):
        flag = gen_flag("sum_ext", dims, keepdim)
        y0 = ops.auto_generate.SumExt()(x0, dims, keepdim)
        compare_outputs(flag, y0, 1e-4)

    x0 = gen_input((32, 1024), "float32")
    _run((0,), False)
    _run((1,), True)
    _run((0, 1), False)


def test_linalg_vector_norm():
    def _run(ord_value, dims, keepdim):
        flag = gen_flag("linalg_vector_norm", ord_value, dims, keepdim)
        y0 = ops.auto_generate.LinalgVectorNorm()(x0, ord_value, dims, keepdim)
        compare_outputs(flag, y0, 1e-4)

    x0 = gen_input((100, 10), "float32")
    for o in [0, 1, 2, 3]:
        _run(o, (0,), True)
        _run(o, (1,), True)
        _run(o, None, False)


def test_inplace_unary():
    def _run(func, data_type):
        flag = gen_flag(get_func_name(func), data_type)
        x0 = Parameter(gen_input((10, 80), data_type), name=flag)
        y0 = func(x0)
        compare_outputs(flag, [y0, x0])

    for item in [[ops.auto_generate.InplaceExp, ["float32", "float16", "bfloat16", "int32"]],
                 [ops.auto_generate.InplaceReLU, ["float32", "float16", "bfloat16", "int32"]]]:
        for d in item[-1]:
            _run(item[0], d)


def test_inplace_binary():
    def _run(func, data_type):
        flag = gen_flag(get_func_name(func), data_type)
        x0 = Parameter(gen_input((10, 80), data_type), name=flag)
        x1 = gen_input((10, 80), data_type)
        y0 = func(x0, x1)
        compare_outputs(flag, [y0, x0])

    for item in [[ops.auto_generate.InplaceDiv, ["float32", "float16", "bfloat16", "int32"]]]:
        for d in item[-1]:
            _run(item[0], d)


def test_muls():
    def _run(data_type, scalar):
        flag = gen_flag("muls", data_type, scalar)
        x0 = gen_input((10, 80), data_type)
        y0 = ops.auto_generate.Muls()(x0, scalar)
        compare_outputs(flag, y0)

    for t in ["float32", "float16", "bfloat16", "int32"]:
        for s in [2, 2.3, 2.176532]:
            _run(t, s)


def test_binary_ext():
    def _run(func, data_type1, data_type2, scalar):
        if data_type1 == "int32" and data_type2 == "int32" and isinstance(scalar, float):
            return
        if data_type1 == "bfloat16" and data_type2 == "float32" and isinstance(scalar, int):
            return
        flag = gen_flag(get_func_name(func), data_type1, data_type2, scalar)
        x0 = gen_input((4, 2, 7, 2, 6, 4), data_type1)
        x1 = gen_input((1, 2, 7, 2, 6, 4), data_type2)
        y0 = func(x0, x1, scalar)
        compare_outputs(flag, y0)

    for f in [ops.auto_generate.AddExt(), ops.auto_generate.SubExt()]:
        for d1 in ["float32", "float16", "bfloat16", "int32"]:
            for d2 in ["float32", "float16", "bfloat16", "int32"]:
                for s in [2, 1, 2.324561]:
                    _run(f, d1, d2, s)


def test_inplace_binary_ext():
    def _run(func, data_type1, data_type2, scalar):
        if data_type1 == "int32" and data_type2 in ["float32", "float16", "bfloat16"]:
            return
        if data_type1 == "int32" and data_type2 == "int32" and isinstance(scalar, float):
            return
        if data_type2 == "int32" and data_type1 in ["float32", "float16", "bfloat16"] and isinstance(scalar, float):
            return
        flag = gen_flag(get_func_name(func), data_type1, data_type2, scalar)
        x0 = gen_input((4, 2, 7, 2, 6, 4), data_type1)
        x1 = gen_input((1, 2, 7, 2, 6, 4), data_type2)
        y0 = func(x0, x1, scalar)
        compare_outputs(flag, y0)

    for f in [ops.auto_generate.InplaceAddExt(), ops.auto_generate.InplaceSubExt()]:
        for d1 in ["float32", "float16", "bfloat16", "int32"]:
            for d2 in ["float32", "float16", "bfloat16", "int32"]:
                for s in [2, 1, 2.324561]:
                    _run(f, d1, d2, s)


def test_dense():
    def _run(shape1, shape2, shape_bias, data_type):
        flag = gen_flag("dense", shape1, shape2, shape_bias, data_type)
        x0 = gen_input(shape1, data_type, data_range=0.01)
        x1 = gen_input(shape2, data_type, data_range=0.01)
        x2 = gen_input(shape_bias, data_type, data_range=0.01) if shape_bias else None
        y0 = ops.auto_generate.Dense()(x0, x1, x2)
        compare_outputs(flag, y0, 4e-3 if data_type == "bfloat16" else 1e-3)

    for d in ["float16", "bfloat16"]:
        _run((4096, 7168), (2112, 7168), (2112,), d)
        _run((4096, 7168), (2112, 7168), None, d)
        _run((4, 4096, 7168), (2112, 7168), (2112,), d)
        _run((4, 4096, 7168), (2112, 7168), None, d)


def test_matmul():
    def _run(func, shape1, shape2, data_type, transpose_a, transpose_b):
        flag = gen_flag(get_func_name(func), shape1, shape2, data_type, transpose_a, transpose_b)
        x0 = gen_input(shape1, data_type, data_range=0.01)
        x1 = gen_input(shape2, data_type, data_range=0.01)
        y0 = func(transpose_a, transpose_b)(x0, x1)
        compare_outputs(flag, y0, 4e-3 if data_type == "bfloat16" else 1e-3)

    _run(ops.auto_generate.MatMul, (4096, 1536), (16384, 1536), "float16", False, True)
    _run(ops.auto_generate.MatMul, (4096, 1536), (1536, 8192), "bfloat16", False, False)
    _run(ops.auto_generate.BatchMatMul, (4, 4096, 1536), (1, 8192, 1536), "float16", False, True)
    _run(ops.auto_generate.BatchMatMul, (4096, 1024), (4, 8, 1024, 1024), "bfloat16", False, True)


def test_matmul_ext():
    def _run(func, shape1, shape2, data_type):
        flag = gen_flag(get_func_name(func), shape1, shape2, data_type)
        x0 = gen_input(shape1, data_type, data_range=0.01)
        x1 = gen_input(shape2, data_type, data_range=0.01)
        y0 = func(x0, x1)
        compare_outputs(flag, y0, 4e-3 if data_type == "bfloat16" else 1e-3)

    _run(mint.matmul, (2, 4096, 1024), (1024, 2048), "float16")
    _run(mint.matmul, (4096, 1024), (4, 1024, 2048), "bfloat16")
    _run(ops.auto_generate.BatchMatMulExt(), (4, 4096, 7168), (4, 7168, 2112), "float16")
    _run(ops.auto_generate.BatchMatMulExt(), (4, 4096, 7168), (4, 7168, 2112), "bfloat16")


def test_matmul_ext_view():
    def _run_transpose(func, shape1, shape2, data_type, trans_axis):
        flag = gen_flag(get_func_name(func), "transpose", shape1, shape2, data_type, trans_axis)
        x0 = gen_input(shape1, data_type, data_range=0.01)
        x1 = gen_input(shape2, data_type, data_range=0.01)
        y0 = func(x0, ops.Transpose()(x1, trans_axis))
        compare_outputs(flag, y0, 4e-3 if data_type == "bfloat16" else 1e-3)

    _run_transpose(mint.matmul, (2, 4096, 1024), (2048, 1024), "float16", (1, 0))
    _run_transpose(mint.matmul, (4096, 1024), (4, 2048, 1024), "float16", (0, 2, 1))
    _run_transpose(ops.auto_generate.BatchMatMulExt(), (4, 4096, 7168), (7168, 4, 2112), "float16", (1, 0, 2))


def test_batch_norm_stats():
    def _run(shape, eps, data_type):
        flag = gen_flag("batch_norm_stats", shape)
        x0 = gen_input(shape, data_type)
        outputs = ops.auto_generate.BatchNormStats()(x0, eps)
        compare_outputs(flag, outputs, 1e-4)

    _run((1, 32, 2, 4), 1e-5, "float32")
    _run((30, 32, 176, 320), 1e-5, "float32")


def test_batch_gather_stats_with_counts():
    def _run(rank, input_shape, running_mean_shape, running_var_shape, momentum, eps, data_type):
        flag = gen_flag("batch_gather_stats_with_counts", rank, input_shape, running_mean_shape, running_var_shape,
                        momentum, eps, data_type)
        n, c, h, w = input_shape
        np_type, ms_type = trans_data_type(data_type)
        mean_np = np.random.normal(0, 1, (rank, c)).astype(np_type)
        invstd_np = np.abs(np.random.normal(0, 1, (rank, c)).astype(np_type)) + 1e-5
        counts = [[(n + i) * h * w] for i in range(rank)]
        counts_np = np.array(counts).astype(np_type)
        global_stats_np = np.concatenate((mean_np, invstd_np, counts_np), axis=-1)
        x0 = gen_input(input_shape, data_type)
        global_stats = Tensor(global_stats_np, ms_type)
        running_mean = Parameter(gen_input(running_mean_shape, data_type),
                                 name="{}_{}".format(flag, "running_mean")) if running_mean_shape else None
        running_var = Parameter(gen_input(running_var_shape, data_type),
                                name="{}_{}".format(flag, "running_var")) if running_var_shape else None
        mean_all, invstd_all, count_all = mint.split(global_stats, rank, 1)
        outputs = ops.auto_generate.BatchNormGatherStatsWithCounts()(x0, mean_all, invstd_all, running_mean,
                                                                     running_var, momentum, eps, count_all.view(-1))
        outputs = list(outputs)
        outputs.append(running_mean)
        outputs.append(running_var)
        compare_outputs(flag, outputs, 1e-4)

    for s in [(1, 32, 2, 4), (30, 32, 176, 320)]:
        _run(4, s, (s[1],), (s[1],), 0.1, 1e-5, "float32")
        _run(4, s, None, None, 0.1, 1e-5, "float32")


def test_batch_norm_element():
    def _run(input_shape, weight_shape, bias_shape, mean_shape, invstd_shape, eps, data_type):
        flag = gen_flag("batch_norm_element", input_shape, weight_shape, bias_shape, mean_shape, invstd_shape, eps,
                        data_type)
        x0 = gen_input(input_shape, data_type)
        weight = gen_input(weight_shape, data_type) if weight_shape else None
        bias = gen_input(bias_shape, data_type) if bias_shape else None
        mean = gen_input(mean_shape, data_type) if mean_shape else None
        invstd = gen_input(invstd_shape, data_type, is_positive=True) if invstd_shape else None
        outputs = ops.auto_generate.BatchNormElemt()(x0, weight, bias, mean, invstd, eps)
        compare_outputs(flag, outputs, 1e-4)

    for s in [(1, 32, 2, 4), (30, 32, 176, 320)]:
        c = s[1]
        _run(s, (c,), (c,), (c,), (c,), 1e-5, "float32")
        _run(s, None, (c,), (c,), (c,), 1e-5, "float32")
        _run(s, (c,), None, (c,), (c,), 1e-5, "float32")
        _run(s, None, None, (c,), (c,), 1e-5, "float32")


def test_batch_norm_element_grad():
    def _run(rank, input_shape, data_type):
        flag = gen_flag("batch_norm_element_grad", input_shape, data_type)
        n, c, h, w = input_shape
        np_type, ms_type = trans_data_type(data_type)
        dout = gen_input(input_shape, data_type)
        x = gen_input(input_shape, data_type)
        mean = gen_input((c,), data_type)
        invstd = gen_input((c,), data_type, is_positive=True)
        weight = gen_input((c,), data_type)
        sumd_dy = gen_input((c,), data_type)
        sum_dy_xmu = gen_input((c,), data_type)
        counts = [[(n + i) * h * w] for i in range(rank)]
        counts_np = np.array(counts).astype(np_type)
        count = Tensor(counts_np, ms_type)
        outputs = ops.auto_generate.BatchNormElemtGrad()(dout, x, mean, invstd, weight, sumd_dy, sum_dy_xmu, count)
        compare_outputs(flag, outputs, 1e-4)

    _run(4, (1, 32, 2, 4), "float32")
    _run(4, (30, 32, 176, 320), "float32")
