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
"""line search"""
from typing import NamedTuple


class _LineSearchState(NamedTuple):
    """
    Results of line search state.
    """
    done: bool
    failed: bool
    i: int
    a_i1: float
    phi_i1: float
    dphi_i1: float
    nfev: int
    ngev: int
    a_star: float
    phi_star: float
    dphi_star: float
    g_star: float


class _LineSearchResults(NamedTuple):
    """Results of line search results.

    Args:
        failed (bool): `True`` if the strong Wolfe criteria were satisfied
        nit (int): number of iterations
        nfev (int): number of functions evaluations
        ngev (int): number of gradients evaluations
        k (int): number of iterations
        a_k (int): step size
        f_k (float): final function value
        g_k (float): final gradient value
        status (bool): end status
    """
    failed: bool
    nit: int
    nfev: int
    ngev: int
    k: int
    a_k: int
    f_k: float
    g_k: float
    status: bool


def line_search(f, xk, pk, old_fval=None, old_old_fval=None, gfk=None, c1=1e-4,
                c2=0.9, maxiter=20) -> _LineSearchResults:
    """Inexact line search that satisfies strong Wolfe conditions.

    Algorithm 3.5 from Wright and Nocedal, 'Numerical Optimization', 1999, pg. 59-61

    Args:
        fun (function): function of the form f(x) where x is a flat Tensor and returns a real
            scalar. The function should be composed of operations with vjp defined.
        x0 (Tensor): initial guess.
        pk (Tensor): direction to search in. Assumes the direction is a descent direction.
        old_fval, gfk (float): initial value of value_and_gradient as position.
        old_old_fval (float): unused argument, only for scipy API compliance.
        maxiter (int): maximum number of iterations to search
        c1, c2 (float): Wolfe criteria constant, see ref.

    Returns:
        LineSearchResults
    """
