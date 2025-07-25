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
# ============================================================================
"""Test numpy types."""
import pytest
import mindspore as ms
from mindspore.common import np_dtype
from mindspore.common.initializer import initializer, Constant
import numpy as np

np_dtypes = [np_dtype.bfloat16, np_dtype.float8_e5m2, np_dtype.float8_e4m3fn, np_dtype.hifloat8]
ms_dtypes = [ms.bfloat16, ms.float8_e5m2, ms.float8_e4m3fn, ms.hifloat8]
rtols = [0.01, 0.1, 0.1, 0.1]
atols = [0.01, 0.1, 0.1, 0.1]


@pytest.mark.parametrize("np_type", np_dtypes)
def test_np_type_create_array(np_type):
    """
    Feature: Numpy array with type of np_type.
    Description: Test Numpy array with type of np_type.
    Expectation: Success.
    """
    x = np.array([1, 2, 3], dtype=np_type)
    assert x.dtype == np_type
    assert x.shape == (3,)
    assert np.allclose(x, np.array([1, 2, 3], dtype=np.float32))


@pytest.mark.parametrize("np_type, rtol, atol", zip(np_dtypes, rtols, atols))
def test_np_type_numpy_func(np_type, rtol, atol):
    """
    Feature: Numpy functions with type of np_type.
    Description: Test Numpy functions with type of np_type.
    Expectation: Success.
    """
    x_f32 = np.array([0.5, 1.5], dtype=np.float32)
    y_f32 = np.array([1.5, 0.5], dtype=np.float32)
    x_np = np.array([0.5, 1.5], dtype=np_type)
    y_np = np.array([1.5, 0.5], dtype=np_type)
    # Math operations
    assert np.allclose(np.add(x_np, y_np), np.add(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.subtract(x_np, y_np), np.subtract(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.multiply(x_np, y_np), np.multiply(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.divide(x_np, y_np), np.divide(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.logaddexp(x_np, y_np), np.logaddexp(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.logaddexp2(x_np, y_np), np.logaddexp2(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.negative(x_np), np.negative(x_f32), rtol, atol)
    assert np.allclose(np.positive(x_np), np.positive(x_f32), rtol, atol)
    assert np.allclose(np.true_divide(x_np, y_np), np.true_divide(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.floor_divide(x_np, y_np), np.floor_divide(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.power(x_np, y_np), np.power(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.remainder(x_np, y_np), np.remainder(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.mod(x_np, y_np), np.mod(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.fmod(x_np, y_np), np.fmod(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.divmod(x_np, y_np), np.divmod(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.absolute(x_np), np.absolute(x_f32), rtol, atol)
    assert np.allclose(np.fabs(x_np), np.fabs(x_f32), rtol, atol)
    assert np.allclose(np.rint(x_np), np.rint(x_f32), rtol, atol)
    assert np.allclose(np.sign(x_np), np.sign(x_f32), rtol, atol)
    assert np.allclose(np.heaviside(x_np, y_np), np.heaviside(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.conjugate(x_np), np.conjugate(x_f32), rtol, atol)
    assert np.allclose(np.exp(x_np), np.exp(x_f32), rtol, atol)
    assert np.allclose(np.exp2(x_np), np.exp2(x_f32), rtol, atol)
    assert np.allclose(np.expm1(x_np), np.expm1(x_f32), rtol, atol)
    assert np.allclose(np.log(x_np), np.log(x_f32), rtol, atol)
    assert np.allclose(np.log1p(x_np), np.log1p(x_f32), rtol, atol)
    assert np.allclose(np.log2(x_np), np.log2(x_f32), rtol, atol)
    assert np.allclose(np.log10(x_np), np.log10(x_f32), rtol, atol)
    assert np.allclose(np.sqrt(x_np), np.sqrt(x_f32), rtol, atol)
    assert np.allclose(np.square(x_np), np.square(x_f32), rtol, atol)
    assert np.allclose(np.cbrt(x_np), np.cbrt(x_f32), rtol, atol)
    assert np.allclose(np.reciprocal(x_np), np.reciprocal(x_f32), rtol, atol)
    # Trigonometric functions
    assert np.allclose(np.sin(x_np), np.sin(x_f32), rtol, atol)
    assert np.allclose(np.cos(x_np), np.cos(x_f32), rtol, atol)
    assert np.allclose(np.tan(x_np), np.tan(x_f32), rtol, atol)
    assert np.allclose(np.arcsin(x_np), np.arcsin(x_f32), rtol, atol, equal_nan=True)
    assert np.allclose(np.arccos(x_np), np.arccos(x_f32), rtol, atol, equal_nan=True)
    assert np.allclose(np.arctan(x_np), np.arctan(x_f32), rtol, atol, equal_nan=True)
    assert np.allclose(np.arctan2(x_np, y_np), np.arctan2(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.hypot(x_np, y_np), np.hypot(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.sinh(x_np), np.sinh(x_f32), rtol, atol)
    assert np.allclose(np.cosh(x_np), np.cosh(x_f32), rtol, atol)
    assert np.allclose(np.tanh(x_np), np.tanh(x_f32), rtol, atol)
    assert np.allclose(np.arcsinh(x_np), np.arcsinh(x_f32), rtol, atol, equal_nan=True)
    assert np.allclose(np.arccosh(x_np), np.arccosh(x_f32), rtol, atol, equal_nan=True)
    assert np.allclose(np.arctanh(x_np), np.arctanh(x_f32), rtol, atol, equal_nan=True)
    assert np.allclose(np.deg2rad(x_np), np.deg2rad(x_f32), rtol, atol)
    assert np.allclose(np.rad2deg(x_np), np.rad2deg(x_f32), rtol, atol)
    # Comparison functions
    assert np.allclose(np.equal(x_np, y_np), np.equal(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.not_equal(x_np, y_np), np.not_equal(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.less(x_np, y_np), np.less(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.less_equal(x_np, y_np), np.less_equal(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.greater(x_np, y_np), np.greater(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.greater_equal(x_np, y_np), np.greater_equal(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.maximum(x_np, y_np), np.maximum(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.minimum(x_np, y_np), np.minimum(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.fmax(x_np, y_np), np.fmax(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.fmin(x_np, y_np), np.fmin(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.logical_and(x_np, y_np), np.logical_and(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.logical_or(x_np, y_np), np.logical_or(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.logical_xor(x_np, y_np), np.logical_xor(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.logical_not(x_np), np.logical_not(x_f32), rtol, atol)
    # Floating point functions
    assert np.allclose(np.isfinite(x_np), np.isfinite(x_f32), rtol, atol)
    assert np.allclose(np.isinf(x_np), np.isinf(x_f32), rtol, atol)
    assert np.allclose(np.isnan(x_np), np.isnan(x_f32), rtol, atol)
    assert np.allclose(np.signbit(x_np), np.signbit(x_f32), rtol, atol)
    assert np.allclose(np.copysign(x_np, y_np), np.copysign(x_f32, y_f32), rtol, atol)
    assert np.allclose(np.modf(x_np), np.modf(x_f32), rtol, atol)
    assert np.allclose(np.ldexp(x_np, [1, 2]), np.ldexp(x_f32, [1, 2]), rtol, atol)
    assert np.allclose(np.frexp(x_np)[0], np.frexp(x_f32)[0], rtol, atol)
    assert np.allclose(np.frexp(x_np)[1], np.frexp(x_f32)[1], rtol, atol)
    assert np.allclose(np.floor(x_np), np.floor(x_f32), rtol, atol)
    assert np.allclose(np.ceil(x_np), np.ceil(x_f32), rtol, atol)
    assert np.allclose(np.trunc(x_np), np.trunc(x_f32), rtol, atol)
    if np_type != np_dtype.hifloat8:
        # hifloat8 does not support nextafter
        assert np.allclose(np.nextafter(x_np, y_np), np.nextafter(x_f32, y_f32), rtol, atol)


@pytest.mark.parametrize("np_type, ms_type", zip(np_dtypes, ms_dtypes))
def test_np_dtype_asnumpy(np_type, ms_type):
    """
    Feature: Tensor asnumpy() with type of np_type.
    Description: Test Tensor asnumpy() method with type of np_type.
    Expectation: Success.
    """
    x = ms.Tensor([1, 2, 3], dtype=ms_type)
    np_x = x.asnumpy()
    assert np_x.dtype == np_type
    assert np_x.shape == (3,)
    assert np.allclose(np_x, np.array([1, 2, 3], dtype=np.float32))


@pytest.mark.parametrize("np_type, ms_type", zip(np_dtypes, ms_dtypes))
def test_bf16_bool(np_type, ms_type):
    """
    Feature: Tensor __bool__ with type of np_type.
    Description: The __bool__ method in Tensor is implemented by numpy, test type of np_type.
    Expectation: Success.
    """
    x1 = ms.Tensor(1, dtype=ms_type)
    x2 = ms.Tensor([1], dtype=ms_type)
    x3 = ms.Tensor([1, 2, 3], dtype=ms_type)
    assert bool(x1) == bool(np.array(1, dtype=np_type))
    assert bool(x2) == bool(np.array([1], dtype=np_type))
    with pytest.raises(ValueError, match="more than one element is ambiguous"):
        bool(x3)


@pytest.mark.parametrize("np_type, ms_type", zip(np_dtypes, ms_dtypes))
def test_bf16_int(np_type, ms_type):
    """
    Feature: Tensor __int__ with type of np_type.
    Description: The __int__ method in Tensor is implemented by numpy, test type of np_type.
    Expectation: Success.
    """
    x1 = ms.Tensor(1, dtype=ms_type)
    x2 = ms.Tensor([1], dtype=ms_type)
    x3 = ms.Tensor([1, 2, 3], dtype=ms_type)
    assert int(x1) == int(np.array(1, dtype=np.float32))
    assert int(x2) == int(np.array([1], dtype=np.float32))
    with pytest.raises(ValueError, match="Only one element tensors can be converted to Python scalars"):
        int(x3)


@pytest.mark.parametrize("np_type, ms_type", zip(np_dtypes, ms_dtypes))
def test_bf16_float(np_type, ms_type):
    """
    Feature: Tensor __float__ with type of np_type.
    Description: The __float__ method in Tensor is implemented by numpy, test type of np_type.
    Expectation: Success.
    """
    x1 = ms.Tensor(1, dtype=ms_type)
    x2 = ms.Tensor([1], dtype=ms_type)
    x3 = ms.Tensor([1, 2, 3], dtype=ms_type)
    assert float(x1) == float(np.array(1, dtype=np.float32))
    assert float(x2) == float(np.array([1], dtype=np.float32))
    with pytest.raises(ValueError, match="Only one element tensors can be converted to Python scalars"):
        float(x3)


@pytest.mark.parametrize("ms_type", ms_dtypes)
def test_bf16_index(ms_type):
    """
    Feature: Tensor __index__ with type of np_type.
    Description: The __index__ method in Tensor is implemented by numpy, test type of np_type.
    Expectation: Success.
    """
    x = ms.Tensor(1, dtype=ms_type)
    with pytest.raises(ValueError, match="Only integer tensors of a single element can be converted to an index"):
        a = [1, 2, 3]
        _ = a[x]


@pytest.mark.parametrize("ms_type", ms_dtypes)
def test_bf16_str(ms_type):
    """
    Feature: Tensor __str__ with type of np_type.
    Description: The __str__ method in Tensor is implemented by numpy, test type of np_type.
    Expectation: Success.
    """
    x = ms.Tensor([1, 2, 3], dtype=ms_type)
    assert str(x) == "[1.000000 2.000000 3.000000]"


@pytest.mark.parametrize("ms_type, rtol, atol", zip(ms_dtypes, rtols, atols))
def test_bf16_item(ms_type, rtol, atol):
    """
    Feature: Tensor __item__ with type of np_type.
    Description: The __item__ method in Tensor is implemented by numpy, test type of np_type.
    Expectation: Success.
    """
    x = ms.Tensor(1.2, ms_type)
    assert np.allclose(float(x.item()), 1.2, rtol, atol)


@pytest.mark.parametrize("ms_type, rtol, atol", zip(ms_dtypes, rtols, atols))
def test_bf16_init_data(ms_type, rtol, atol):
    """
    Feature: Tensor init_data with type of np_type.
    Description: The init_data method in Tensor is implemented by numpy, test type of np_type.
    Expectation: Success.
    """
    x = initializer(Constant(1), [2, 2], ms_type)
    out = x.init_data()
    assert np.allclose(out.asnumpy(), np.array([[1, 1], [1, 1]], dtype=np.float32), rtol, atol)
