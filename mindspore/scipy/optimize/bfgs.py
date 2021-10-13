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
"""BFGS"""
from typing import NamedTuple

from mindspore import nn
from mindspore.common import Tensor
from mindspore import numpy as mnp
from mindspore.ops import functional as F

from ..utils import _to_tensor


class _BFGSResults(NamedTuple):
    """Results from BFGS optimization.

    Arg
        converged (bool): `True`` if minimization converged.
        failed (bool): `True`` if line search failed.
        k (int): the number of iterations of the BFGS update.
        nfev (int): total number of objective evaluations performed.
        ngev (int): total number of jacobian evaluations
        nhev (int): total number of hessian evaluations
        x_k (Tensor): containing the last argument value found during the search. If
            the search converged, then this value is the argmin of the objective
            function.
        f_k (Tensor): containing the value of the objective function at `x_k`. If the
            search converged, then this is the (local) minimum of the objective
            function.
        g_k (Tensor): containing the gradient of the objective function at `x_k`. If
            the search converged the l2-norm of this tensor should be below the
            tolerance.
        H_k (Tensor): containing the inverse of the estimated Hessian.
        status (int): describing end state.
        line_search_status (int): describing line search end state (only means
            something if line search fails).
    """
    converged: bool
    failed: bool
    k: int
    nfev: int
    ngev: int
    nhev: int
    x_k: Tensor
    f_k: Tensor
    g_k: Tensor
    H_k: Tensor
    old_old_fval: Tensor
    status: int
    line_search_status: int


class MinimizeBfgs(nn.Cell):
    """minimize bfgs"""

    def __init__(self, func):
        """Initialize MinimizeBfgs."""
        super(MinimizeBfgs, self).__init__()

        self.func = func

    def construct(self, x0, maxiter=None, norm=mnp.inf, gtol=1e-5, line_search_maxiter=10):
        def _calc_alpha_by_armijo(func, x_k, p_k, g_k, maxiter=None, c=1.e-4, v=0.5):
            i = _to_tensor(0)
            v = _to_tensor(v)
            alpha = v ** i
            f_k = func(x_k)
            x_next = x_k + alpha * p_k
            f_next = func(x_next)

            while i < maxiter:
                if f_next <= f_k + c * alpha * mnp.dot(p_k, g_k):
                    break
                i += 1
                alpha = v ** i
                x_next = x_k + alpha * p_k
                f_next = func(x_next)
            g_next = F.grad(func, grad_first_param=True)(x_next)
            return {"x_next": x_next, "f_k": f_next, "g_k": g_next}

        def _my_norm(x, ord_=None):
            if ord_ == mnp.inf:
                res = mnp.max(mnp.abs(x))
            else:
                res = mnp.sqrt(mnp.sum(x ** 2))
            return res

        if maxiter is None:
            maxiter = mnp.size(x0) * 200

        d = x0.shape[0]
        initial_H = mnp.eye(d, dtype=x0.dtype)
        f_0 = self.func(x0)
        g_0 = F.grad(self.func, grad_first_param=True)(x0)

        state = {"converged": _my_norm(g_0, ord_=mnp.inf) < gtol,
                 "failed": False,
                 "k": _to_tensor(0),
                 "nfev": 1,
                 "ngev": 1,
                 "nhev": 0,
                 "x_k": x0,
                 "f_k": f_0,
                 "g_k": g_0,
                 "H_k": initial_H,
                 "old_old_fval": f_0 + _my_norm(g_0) / 2,
                 "status": 0,
                 "line_search_status": 0}

        while state["k"] < maxiter:
            p_k = -1 * mnp.dot(state["H_k"], state["g_k"])
            line_search_results = _calc_alpha_by_armijo(self.func, state["x_k"], p_k, state["g_k"], maxiter)
            s_k = line_search_results["x_next"] - state["x_k"]
            s_k = F.depend(s_k, line_search_results["g_k"])
            x_kp1 = state["x_k"] + s_k
            f_kp1 = line_search_results["f_k"]
            g_kp1 = line_search_results["g_k"]
            y_k = g_kp1 - state["g_k"]
            rho_k = mnp.reciprocal(mnp.dot(y_k, s_k))

            sy_k = mnp.expand_dims(s_k, axis=1) * mnp.expand_dims(y_k, axis=0)
            term1 = rho_k * sy_k
            sy_k_2 = mnp.expand_dims(y_k, axis=1) * mnp.expand_dims(s_k, axis=0)
            term2 = rho_k * sy_k_2
            I = mnp.eye(d)
            term3 = mnp.matmul(I - term1, state["H_k"])
            term4 = mnp.matmul(term3, I - term2)
            term5 = rho_k * (mnp.expand_dims(s_k, axis=1) * mnp.expand_dims(s_k, axis=0))
            H_kp1 = term4 + term5
            converged = _my_norm(g_kp1, ord_=norm) < gtol

            state["old_old_fval"] = state["f_k"]
            state["converged"] = converged
            state["k"] = state["k"] + 1
            state["x_k"] = x_kp1
            state["f_k"] = f_kp1
            state["g_k"] = g_kp1
            state["H_k"] = H_kp1

            if state["converged"]:
                break

        status = mnp.where(
            state["converged"],
            0,  # converged
            mnp.where(
                state["k"] == maxiter,
                1,  # max iters reached
                mnp.where(
                    state["failed"],
                    2 + state["line_search_status"],  # ls failed (+ reason)
                    -1,  # undefined
                )
            )
        )
        state["status"] = status
        return state


def minimize_bfgs(func, x0, maxiter=None, norm=mnp.inf, gtol=1e-5, line_search_maxiter=10):
    """Minimize a function using BFGS.

    Implements the BFGS algorithm from
        Algorithm 6.1 from Wright and Nocedal, 'Numerical Optimization', 1999, pg.
        136-143.

    Args:
        fun (Callable): function of the form f(x) where x is a flat Tensor and returns a real
            scalar. The function should be composed of operations with vjp defined.
        x0 (Tensor): initial guess.
        maxiter (int, optional): maximum number of iterations.
        norm (float): order of norm for convergence check. Default inf.
        gtol (float): terminates minimization when |grad|_norm < g_tol.
        line_search_maxiter (int): maximum number of linesearch iterations.

    Returns:
        Optimization result.
    """

    if maxiter is None:
        maxiter = mnp.size(x0) * 200

    state = MinimizeBfgs(func)(x0, maxiter, norm, gtol)
    # If running in graph mode, the state is a tuple.
    if isinstance(state, tuple):
        state = _BFGSResults(converged=state[0],
                             failed=state[1],
                             k=state[2],
                             nfev=state[3],
                             ngev=state[4],
                             nhev=state[5],
                             x_k=state[6],
                             f_k=state[7],
                             g_k=state[8],
                             H_k=state[9],
                             old_old_fval=state[10],
                             status=state[11],
                             line_search_status=state[12])
    else:
        state = _BFGSResults(converged=state["converged"],
                             failed=state["failed"],
                             k=state["k"],
                             nfev=state["nfev"],
                             ngev=state["ngev"],
                             nhev=state["nhev"],
                             x_k=state["x_k"],
                             f_k=state["f_k"],
                             g_k=state["g_k"],
                             H_k=state["H_k"],
                             old_old_fval=state["old_old_fval"],
                             status=state["status"],
                             line_search_status=state["line_search_status"])
    return state
