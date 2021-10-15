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
"""L-BFGS"""
from typing import NamedTuple
from mindspore.common import Tensor


class LBFGSResults(NamedTuple):
    """Results from L-BFGS optimization

    Args:
        converged (bool): `True`` if minimization converged
        failed (bool): `True`` if non-zero status and not converged
        k (int): number of iterations of the main loop (optimisation steps)
        nfev (int): total number of objective evaluations performed.
        ngev (int): total number of jacobian evaluations
        x_k (Tensor): containing the last argument value found during the search. If
            the search converged, then this value is the argmin of the objective
            function.
        f_k (Tensor): containing the value of the objective function at `x_k`. If the
            search converged, then this is the (local) minimum of the objective
            function.
        g_k (Tensor): containing the gradient of the objective function at `x_k`. If
            the search converged the l2-norm of this tensor should be below the
            tolerance.
        status (int): describing the status:
            0 = nominal  ,  1 = max iters reached  ,  2 = max fun evals reached
            3 = max grad evals reached  ,  4 = insufficient progress (ftol)
            5 = line search failed
        ls_status (int): describing the end status of the last line search
    """
    converged: bool
    failed: bool
    k: int
    nfev: int
    ngev: int
    x_k: Tensor
    f_k: Tensor
    g_k: Tensor
    s_history: Tensor
    y_history: Tensor
    rho_history: Tensor
    gamma: float
    status: int
    ls_status: int


def _minimize_lbfgs(fun, x0, maxite, norm, maxcor, ftol, gtol, maxfun, maxgrad, maxls) -> LBFGSResults:
    """
    Minimize a function using L-BFGS

    Implements the L-BFGS algorithm from
        Algorithm 7.5 from Wright and Nocedal, 'Numerical Optimization', 1999, pg. 176-185
    And generalizes to complex variables from
        Sorber, L., Barel, M.V. and Lathauwer, L.D., 2012.
        "Unconstrained optimization of real functions in complex variables"
        SIAM Journal on Optimization, 22(3), pp.879-898.

    Args:
        fun (Callable): function of the form f(x) where x is a flat ndarray and returns a real scalar.
            The function should be composed of operations with vjp defined.
        x0 (Tensor): initial guess
        maxiter (Union[None, float], optional): maximum number of iterations
        norm (float, optional): order of norm for convergence check. Default inf.
        maxcor (int, optional): maximum number of metric corrections ("history size")
        ftol (float, optional): terminates the minimization when `(f_k - f_{k+1}) < ftol`
        gtol (float, optional): terminates the minimization when `|g_k|_norm < gtol`
        maxfun (Union[None, float], optional): maximum number of function evaluations
        maxgrad (Union[None, float], optional): maximum number of gradient evaluations
        maxls (int, optional): maximum number of line search steps (per iteration)

    Returns:
        Optimization results.
    """
