# Copyright 2021 Huawei Technologies Co., Ltd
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
"""st for scipy.ops."""
import pytest
import numpy as np
from scipy.linalg import eig, eigvals
from mindspore import Tensor, context
from mindspore.scipy.ops import Eigh, Eig
from tests.st.scipy_st.utils import create_sym_pos_matrix, create_random_rank_matrix, compare_eigen_decomposition


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('shape', [(6, 6), (10, 10)])
@pytest.mark.parametrize('data_type, rtol, atol', [(np.float32, 1e-3, 1e-4), (np.float64, 1e-5, 1e-8),
                                                   (np.complex64, 1e-3, 1e-4), (np.complex128, 1e-5, 1e-8)])
def test_eig(shape, data_type, rtol, atol):
    """
    Feature: ALL To ALL
    Description: test cases for Eig operator
    Expectation: the result match eigenvalue definition and scipy eig
    """
    context.set_context(mode=context.GRAPH_MODE)
    a = create_random_rank_matrix(shape, data_type)
    tensor_a = Tensor(a)

    # Check Eig with eigenvalue definition
    msp_w, msp_v = Eig(True)(tensor_a)
    w, v = msp_w.asnumpy(), msp_v.asnumpy()
    assert np.allclose(a @ v - v @ np.diag(w), np.zeros_like(a), rtol, atol)

    # Check Eig with scipy eig
    mw, mv = w, v
    sw, sv = eig(a)
    compare_eigen_decomposition((mw, mv), (sw, sv), True, rtol, atol)

    # Eig only calculate eigenvalues when compute_v is False
    mw = Eig(False)(tensor_a)
    mw = mw.asnumpy()
    sw = eigvals(a)
    compare_eigen_decomposition((mw,), (sw,), False, rtol, atol)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
@pytest.mark.parametrize('shape', [(2, 4, 4)])
@pytest.mark.parametrize('data_type, rtol, atol', [(np.float32, 1e-3, 1e-4), (np.float64, 1e-5, 1e-8),
                                                   (np.complex64, 1e-3, 1e-4), (np.complex128, 1e-5, 1e-8)])
def test_batch_eig(shape, data_type, rtol, atol):
    """
    Feature: ALL To ALL
    Description: test batch cases for Eig operator
    Expectation: the result match eigenvalue definition
    """
    context.set_context(mode=context.GRAPH_MODE)
    a = create_random_rank_matrix(shape, data_type)
    tensor_a = Tensor(a)

    # Check Eig with eigenvalue definition
    msp_w, msp_v = Eig(True)(tensor_a)
    w, v = msp_w.asnumpy(), msp_v.asnumpy()
    batch_enum = np.empty(shape=shape[:-2])
    for batch_index, _ in np.ndenumerate(batch_enum):
        batch_a = a[batch_index]
        batch_w = w[batch_index]
        batch_v = v[batch_index]
        assert np.allclose(batch_a @ batch_v - batch_v @ np.diag(batch_w), np.zeros_like(batch_a), rtol, atol)


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.platform_x86_gpu_training
@pytest.mark.env_onecard
@pytest.mark.parametrize('n', [4, 6, 9, 10])
def test_eigh(n: int):
    """
    Feature: ALL To ALL
    Description: test cases for eigen decomposition test cases for Ax= lambda * x /( A- lambda * E)X=0
    Expectation: the result match to numpy
    """
    context.set_context(mode=context.GRAPH_MODE)
    rtol = 1e-3
    atol = 1e-4

    a = create_sym_pos_matrix((n, n), np.float32)
    msp_eigh = Eigh(True, True)
    msp_wl, msp_vl = msp_eigh(Tensor(np.array(a).astype(np.float32)))
    msp_eigh = Eigh(True, False)
    msp_wu, msp_vu = msp_eigh(Tensor(np.array(a).astype(np.float32)))
    sym_al = (np.tril((np.tril(a) - np.tril(a).T)) + np.tril(a).T)
    sym_au = (np.triu((np.triu(a) - np.triu(a).T)) + np.triu(a).T)
    assert np.allclose(sym_al @ msp_vl.asnumpy() - msp_vl.asnumpy() @ np.diag(msp_wl.asnumpy()), np.zeros((n, n)), rtol,
                       atol)
    assert np.allclose(sym_au @ msp_vu.asnumpy() - msp_vu.asnumpy() @ np.diag(msp_wu.asnumpy()), np.zeros((n, n)), rtol,
                       atol)

    # test case for real scalar double 64
    a = np.random.rand(n, n)
    rtol = 1e-5
    atol = 1e-8
    msp_eigh = Eigh(True, True)
    msp_wl, msp_vl = msp_eigh(Tensor(np.array(a).astype(np.float64)))
    msp_eigh = Eigh(True, False)
    msp_wu, msp_vu = msp_eigh(Tensor(np.array(a).astype(np.float64)))
    sym_al = (np.tril((np.tril(a) - np.tril(a).T)) + np.tril(a).T)
    sym_au = (np.triu((np.triu(a) - np.triu(a).T)) + np.triu(a).T)
    assert np.allclose(sym_al @ msp_vl.asnumpy() - msp_vl.asnumpy() @ np.diag(msp_wl.asnumpy()), np.zeros((n, n)), rtol,
                       atol)
    assert np.allclose(sym_au @ msp_vu.asnumpy() - msp_vu.asnumpy() @ np.diag(msp_wu.asnumpy()), np.zeros((n, n)), rtol,
                       atol)
    # test for real scalar float64 no vector
    msp_eigh = Eigh(False, True)
    msp_wl0 = msp_eigh(Tensor(np.array(a).astype(np.float64)))
    msp_eigh = Eigh(False, False)
    msp_wu0 = msp_eigh(Tensor(np.array(a).astype(np.float64)))
    assert np.allclose(msp_wl.asnumpy() - msp_wl0.asnumpy(), np.zeros((n, n)), rtol, atol)
    assert np.allclose(msp_wu.asnumpy() - msp_wu0.asnumpy(), np.zeros((n, n)), rtol, atol)

    # test case for complex64
    rtol = 1e-3
    atol = 1e-4
    a = np.array(np.random.rand(n, n), dtype=np.complex64)
    for i in range(0, n):
        for j in range(0, n):
            if i == j:
                a[i][j] = complex(np.random.rand(1, 1), 0)
            else:
                a[i][j] = complex(np.random.rand(1, 1), np.random.rand(1, 1))
    sym_al = (np.tril((np.tril(a) - np.tril(a).T)) + np.tril(a).conj().T)
    sym_au = (np.triu((np.triu(a) - np.triu(a).T)) + np.triu(a).conj().T)
    msp_eigh = Eigh(True, True)
    msp_wl, msp_vl = msp_eigh(Tensor(np.array(a).astype(np.complex64)))
    msp_eigh = Eigh(True, False)
    msp_wu, msp_vu = msp_eigh(Tensor(np.array(a).astype(np.complex64)))
    assert np.allclose(sym_al @ msp_vl.asnumpy() - msp_vl.asnumpy() @ np.diag(msp_wl.asnumpy()), np.zeros((n, n)), rtol,
                       atol)
    assert np.allclose(sym_au @ msp_vu.asnumpy() - msp_vu.asnumpy() @ np.diag(msp_wu.asnumpy()), np.zeros((n, n)), rtol,
                       atol)

    # test for complex128
    rtol = 1e-5
    atol = 1e-8
    a = np.array(np.random.rand(n, n), dtype=np.complex128)
    for i in range(0, n):
        for j in range(0, n):
            if i == j:
                a[i][j] = complex(np.random.rand(1, 1), 0)
            else:
                a[i][j] = complex(np.random.rand(1, 1), np.random.rand(1, 1))
    sym_al = (np.tril((np.tril(a) - np.tril(a).T)) + np.tril(a).conj().T)
    sym_au = (np.triu((np.triu(a) - np.triu(a).T)) + np.triu(a).conj().T)
    msp_eigh = Eigh(True, True)
    msp_wl, msp_vl = msp_eigh(Tensor(np.array(a).astype(np.complex128)))
    msp_eigh = Eigh(True, False)
    msp_wu, msp_vu = msp_eigh(Tensor(np.array(a).astype(np.complex128)))
    assert np.allclose(sym_al @ msp_vl.asnumpy() - msp_vl.asnumpy() @ np.diag(msp_wl.asnumpy()), np.zeros((n, n)), rtol,
                       atol)
    assert np.allclose(sym_au @ msp_vu.asnumpy() - msp_vu.asnumpy() @ np.diag(msp_wu.asnumpy()), np.zeros((n, n)), rtol,
                       atol)

    # test for real scalar complex128 no vector
    msp_eigh = Eigh(False, True)
    msp_wl0 = msp_eigh(Tensor(np.array(a).astype(np.complex128)))
    msp_eigh = Eigh(False, False)
    msp_wu0 = msp_eigh(Tensor(np.array(a).astype(np.complex128)))
    assert np.allclose(msp_wl.asnumpy() - msp_wl0.asnumpy(), np.zeros((n, n)), rtol, atol)
    assert np.allclose(msp_wu.asnumpy() - msp_wu0.asnumpy(), np.zeros((n, n)), rtol, atol)
