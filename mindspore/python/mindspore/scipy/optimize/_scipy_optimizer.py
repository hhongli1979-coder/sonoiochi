# Copyright 2022 Huawei Technologies Co., Ltd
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
"""scipy optimizer"""
from mindspore.ops import functional as F, composite as C, operations as P
from mindspore.nn.cell import Cell
from mindspore.parallel._utils import (_get_device_num, _get_gradients_mean,
                                       _get_parallel_mode, _get_enable_parallel_optimizer)
from mindspore.context import ParallelMode
import mindspore.nn as nn
import mindspore.numpy as mnp
from mindspore.common import Tensor, dtype as mstype
from mindspore.nn.wrap.grad_reducer import DistributedGradReducer
from ...ops.composite import GradOperation

# --------------------------------------------------------Below is Scipy Optimize---------------------------------
from ..utils import _to_tensor, _norm

grad = GradOperation(get_by_list=True, sens_param=True)
concat = P.Concat()
slice_op = P.Slice()


def flatten(weights):
    flatten_weights = [w.flatten() for w in weights]
    flatten_weights = concat(flatten_weights)
    return flatten_weights


def restore(flatten_weights, weights):
    """
    Setting the data of weights with flatten_weights(in-place operation).
    """
    offset = 0
    for w in weights:
        data = slice_op(flatten_weights, (offset,), (w.size))
        data = F.reshape(data, w.shape)
        F.assign(w, data)
        offset += w.size
    return weights


def _cubicmin(a, fa, fpa, b, fb, c, fc):
    """Finds the minimizer for a cubic polynomial that goes through the
    points (a,fa), (b,fb), and (c,fc) with derivative at a of fpa.
    """
    C = fpa
    db = b - a
    dc = c - a
    denom = (db * dc) ** 2 * (db - dc)

    d1 = mnp.zeros((2, 2))
    d1[0, 0] = dc ** 2
    d1[0, 1] = -db ** 2
    d1[1, 0] = -dc ** 3
    d1[1, 1] = db ** 3

    d2 = mnp.zeros((2,))
    d2[0] = fb - fa - C * db
    d2[1] = fc - fa - C * dc

    A, B = mnp.dot(d1, d2.flatten()) / denom

    radical = B * B - 3. * A * C
    xmin = a + (-B + mnp.sqrt(radical)) / (3. * A)
    return xmin


def _quadmin(a, fa, fpa, b, fb):
    """Finds the minimizer for a quadratic polynomial that goes through
    the points (a,fa), (b,fb) with derivative at a of fpa.
    """
    D = fa
    C = fpa
    db = b - a
    B = (fb - D - C * db) / (db ** 2)
    xmin = a - C / (2. * B)
    return xmin


def _zoom(fn, a_low, phi_low, dphi_low, a_high, phi_high, dphi_high, phi_0, g_0, dphi_0, c1, c2, is_run):
    """Implementation of zoom algorithm.
    Algorithm 3.6 from Wright and Nocedal, 'Numerical Optimization', 1999, pg. 59-61.
    Tries cubic, quadratic, and bisection methods of zooming.
    """
    # Constant tensors which avoid loop unrolling
    _FLOAT_ONE = _to_tensor(1., dtype=a_low.dtype)
    _BOOL_FALSE = _to_tensor(False)
    _INT_ZERO = _to_tensor(0)
    state = {
        "done": _BOOL_FALSE,
        "failed": _BOOL_FALSE,
        "j": _INT_ZERO,
        "a_low": a_low,
        "phi_low": phi_low,
        "dphi_low": dphi_low,
        "a_high": a_high,
        "phi_high": phi_high,
        "dphi_high": dphi_high,
        "a_rec": (a_low + a_high) / 2.,
        "phi_rec": (phi_low + phi_high) / 2.,
        "a_star": _FLOAT_ONE,
        "phi_star": phi_low,
        "dphi_star": dphi_low,
        "g_star": g_0,
        "nfev": _INT_ZERO,
        "ngev": _INT_ZERO,
    }

    if mnp.logical_not(is_run):
        return state

    delta1 = 0.2
    delta2 = 0.1
    maxiter = 10  # scipy: 10 jax: 30
    while mnp.logical_not(state["done"]) and state["j"] < maxiter:
        dalpha = state["a_high"] - state["a_low"]
        a = mnp.minimum(state["a_low"], state["a_high"])
        b = mnp.maximum(state["a_low"], state["a_high"])

        cchk = delta1 * dalpha
        qchk = delta2 * dalpha

        a_j_cubic = _cubicmin(state["a_low"], state["phi_low"], state["dphi_low"], state["a_high"],
                              state["phi_high"], state["a_rec"], state["phi_rec"])
        use_cubic = state["j"] > 0 and mnp.isfinite(a_j_cubic) and \
                    mnp.logical_and(a_j_cubic > a + cchk, a_j_cubic < b - cchk)

        a_j_quad = _quadmin(state["a_low"], state["phi_low"], state["dphi_low"], state["a_high"],
                            state["phi_high"])
        use_quad = mnp.logical_not(use_cubic) and mnp.isfinite(a_j_quad) and \
                   mnp.logical_and(a_j_quad > a + qchk, a_j_quad < b - qchk)

        a_j_bisection = (state["a_low"] + state["a_high"]) / 2.0
        use_bisection = mnp.logical_not(use_cubic) and mnp.logical_not(use_quad)

        a_j = mnp.where(use_cubic, a_j_cubic, state["a_rec"])
        a_j = mnp.where(use_quad, a_j_quad, a_j)
        a_j = mnp.where(use_bisection, a_j_bisection, a_j)

        phi_j, g_j, dphi_j = fn(a_j)
        state["nfev"] += 1
        state["ngev"] += 1

        j_to_high = (phi_j > phi_0 + c1 * a_j * dphi_0) or (phi_j >= state["phi_low"])
        state["a_rec"] = mnp.where(j_to_high, state["a_high"], state["a_rec"])
        state["phi_rec"] = mnp.where(j_to_high, state["phi_high"], state["phi_rec"])
        state["a_high"] = mnp.where(j_to_high, a_j, state["a_high"])
        state["phi_high"] = mnp.where(j_to_high, phi_j, state["phi_high"])
        state["dphi_high"] = mnp.where(j_to_high, dphi_j, state["dphi_high"])

        j_to_star = mnp.logical_not(j_to_high) and mnp.abs(dphi_j) <= -c2 * dphi_0
        state["done"] = j_to_star
        state["a_star"] = mnp.where(j_to_star, a_j, state["a_star"])
        state["phi_star"] = mnp.where(j_to_star, phi_j, state["phi_star"])
        state["g_star"] = mnp.where(j_to_star, g_j, state["g_star"])
        state["dphi_star"] = mnp.where(j_to_star, dphi_j, state["dphi_star"])

        low_to_high = mnp.logical_not(j_to_high) and mnp.logical_not(j_to_star) and \
                      dphi_j * (state["a_high"] - state["a_low"]) >= 0.
        state["a_rec"] = mnp.where(low_to_high, state["a_high"], state["a_rec"])
        state["phi_rec"] = mnp.where(low_to_high, state["phi_high"], state["phi_rec"])
        state["a_high"] = mnp.where(low_to_high, a_low, state["a_high"])
        state["phi_high"] = mnp.where(low_to_high, phi_low, state["phi_high"])
        state["dphi_high"] = mnp.where(low_to_high, dphi_low, state["dphi_high"])

        j_to_low = mnp.logical_not(j_to_high) and mnp.logical_not(j_to_star)
        state["a_rec"] = mnp.where(j_to_low, state["a_low"], state["a_rec"])
        state["phi_rec"] = mnp.where(j_to_low, state["phi_low"], state["phi_rec"])
        state["a_low"] = mnp.where(j_to_low, a_j, state["a_low"])
        state["phi_low"] = mnp.where(j_to_low, phi_j, state["phi_low"])
        state["dphi_low"] = mnp.where(j_to_low, dphi_j, state["dphi_low"])

        # next iteration
        state["j"] = state["j"] + 1

    state["failed"] = state["j"] == maxiter
    return state


class LineSearch(nn.Cell):
    """Line Search that satisfies strong Wolfe conditions."""

    def __init__(self, func, weights=None, sens=1.0):
        """Initialize LineSearch."""
        super(LineSearch, self).__init__()
        self.func = func
        self.weights = weights
        self.sens = sens

    def construct(self, xk, inputs, pk, old_fval=None, old_old_fval=None, gfk=None,
                  c1=1e-4, c2=0.9, maxiter=3):
        def fval_and_grad(alpha):
            xkk = xk + alpha * pk
            # fkk = self.func(xkk)
            # gkk = grad(self.func)(xkk)
            restore(xkk, self.weights)
            fkk = self.func(*inputs)
            sens = F.fill(fkk.dtype, fkk.shape, self.sens)
            gkk = grad(self.func, self.weights)(*inputs, sens)
            gkk = flatten(gkk)
            return fkk, gkk, mnp.dot(gkk, pk)

        # Constant tensors which avoid loop unrolling
        _FLOAT_ZERO = _to_tensor(0., dtype=xk.dtype)
        _FLOAT_ONE = _to_tensor(1., dtype=xk.dtype)
        _BOOL_FALSE = _to_tensor(False)
        _INT_ZERO = _to_tensor(0)
        _INT_ONE = _to_tensor(1)

        if old_fval is None or gfk is None:
            nfev, ngev = _INT_ONE, _INT_ONE
            phi_0, g_0, dphi_0 = fval_and_grad(_FLOAT_ZERO)
        else:
            nfev, ngev = _INT_ZERO, _INT_ZERO
            phi_0, g_0 = old_fval, gfk
            dphi_0 = mnp.dot(g_0, pk)

        if old_old_fval is None:
            start_value = _FLOAT_ONE
        else:
            old_phi0 = old_old_fval
            candidate_start_value = 1.01 * 2 * (phi_0 - old_phi0) / dphi_0
            start_value = mnp.where(
                mnp.isfinite(candidate_start_value),
                mnp.minimum(candidate_start_value, _FLOAT_ONE),
                _FLOAT_ONE
            )

        state = {
            "done": _BOOL_FALSE,
            "failed": _BOOL_FALSE,
            "i": _INT_ONE,
            "a_i": _FLOAT_ZERO,
            "phi_i": phi_0,
            "dphi_i": dphi_0,
            "nfev": nfev,
            "ngev": ngev,
            "a_star": _FLOAT_ZERO,
            "phi_star": phi_0,
            "dphi_star": dphi_0,
            "g_star": g_0,
        }

        while mnp.logical_not(state["done"]) and state["i"] <= maxiter:
            a_i = mnp.where(state["i"] > 1, state["a_i"] * 2.0, start_value)
            phi_i, g_i, dphi_i = fval_and_grad(a_i)
            state["nfev"] += 1
            state["ngev"] += 1

            # Armijo condition
            cond1 = (phi_i > phi_0 + c1 * a_i * dphi_0) or \
                    (phi_i >= state["phi_i"] and state["i"] > 1)
            zoom1 = _zoom(fval_and_grad, state["a_i"], state["phi_i"], state["dphi_i"],
                          a_i, phi_i, dphi_i, phi_0, g_0, dphi_0, c1, c2, cond1)
            state["nfev"] += zoom1["nfev"]
            state["ngev"] += zoom1["ngev"]
            state["done"] = cond1
            state["failed"] = cond1 and zoom1["failed"]
            state["a_star"] = mnp.where(cond1, zoom1["a_star"], state["a_star"])
            state["phi_star"] = mnp.where(cond1, zoom1["phi_star"], state["phi_star"])
            state["g_star"] = mnp.where(cond1, zoom1["g_star"], state["g_star"])
            state["dphi_star"] = mnp.where(cond1, zoom1["dphi_star"], state["dphi_star"])

            # Curvature condition
            cond2 = mnp.logical_not(cond1) and mnp.abs(dphi_i) <= -c2 * dphi_0
            state["done"] = state["done"] or cond2
            state["a_star"] = mnp.where(cond2, a_i, state["a_star"])
            state["phi_star"] = mnp.where(cond2, phi_i, state["phi_star"])
            state["g_star"] = mnp.where(cond2, g_i, state["g_star"])
            state["dphi_star"] = mnp.where(cond2, dphi_i, state["dphi_star"])

            # Satisfying the strong wolf conditions
            cond3 = mnp.logical_not(cond1) and mnp.logical_not(cond2) and dphi_i >= 0.
            zoom2 = _zoom(fval_and_grad, a_i, phi_i, dphi_i, state["a_i"], state["phi_i"],
                          state["dphi_i"], phi_0, g_0, dphi_0, c1, c2, cond3)
            state["nfev"] += zoom2["nfev"]
            state["ngev"] += zoom2["ngev"]
            state["done"] = state["done"] or cond3
            state["failed"] = state["failed"] or (cond3 and zoom2["failed"])
            state["a_star"] = mnp.where(cond3, zoom2["a_star"], state["a_star"])
            state["phi_star"] = mnp.where(cond3, zoom2["phi_star"], state["phi_star"])
            state["g_star"] = mnp.where(cond3, zoom2["g_star"], state["g_star"])
            state["dphi_star"] = mnp.where(cond3, zoom2["dphi_star"], state["dphi_star"])

            # next iteration
            state["i"] += 1
            state["a_i"] = a_i
            state["phi_i"] = phi_i
            state["dphi_i"] = dphi_i

        state["status"] = mnp.where(
            state["failed"],
            1,  # zoom failed
            mnp.where(
                state["i"] > maxiter,
                3,  # maxiter reached
                0,  # passed (should be)
            ),
        )
        state["a_star"] = mnp.where(
            _to_tensor(state["a_star"].dtype != mstype.float64)
            and (mnp.abs(state["a_star"]) < 1e-8),
            mnp.sign(state["a_star"]) * 1e-8,
            state["a_star"],
        )
        return state


# --------------------------------------------------------Above is Scipy Optimize---------------------------------

class MinimizeBfgs(nn.Cell):
    """minimize bfgs"""

    def __init__(self, func, weights=None, sens=1.0):
        """Initialize MinimizeBfgs."""
        super(MinimizeBfgs, self).__init__()
        self.func = func
        self.weights = weights
        self.sens = sens
        self.line_search = LineSearch(func, weights, sens)

    def construct(self, x0, inputs, maxiter=None, norm=mnp.inf, gtol=1e-5, line_search_maxiter=10):
        # Constant tensors which avoid loop unrolling
        _BOOL_FALSE = _to_tensor(False)
        _INT_ZERO = _to_tensor(0)
        _INT_ONE = _to_tensor(1)

        if maxiter is None:
            maxiter = mnp.size(x0) * 200

        d = x0.shape[0]
        I = mnp.eye(d, dtype=x0.dtype)
        # f_0 = self.func(x0)
        # g_0 = grad(self.func)(x0)

        restore(x0, self.weights)
        f_0 = self.func(*inputs)
        sens = F.fill(f_0.dtype, f_0.shape, self.sens)
        g_0 = grad(self.func, self.weights)(*inputs, sens)
        g_0 = flatten(g_0)

        state = {
            "converged": _norm(g_0, ord_=mnp.inf) < gtol,
            "failed": _BOOL_FALSE,
            "k": _INT_ZERO,
            "nfev": _INT_ONE,
            "ngev": _INT_ONE,
            "nhev": _INT_ZERO,
            "x_k": x0,
            "f_k": f_0,
            "g_k": g_0,
            "H_k": I,
            "old_old_fval": f_0 + _norm(g_0) / 2,
            "status": _INT_ZERO,
            "line_search_status": _INT_ZERO
        }

        while state["k"] < maxiter:
            p_k = -1 * mnp.dot(state["H_k"], state["g_k"])
            line_search_results = self.line_search(state["x_k"],
                                                   inputs,
                                                   p_k,
                                                   old_fval=state["f_k"],
                                                   old_old_fval=state["old_old_fval"],
                                                   gfk=state["g_k"],
                                                   maxiter=line_search_maxiter)
            state["nfev"] += line_search_results["nfev"]
            state["ngev"] += line_search_results["ngev"]
            state["failed"] = line_search_results["failed"] or mnp.logical_not(line_search_results["done"])
            state["line_search_status"] = line_search_results["status"]

            if state["failed"]:
                break

            s_k = line_search_results["a_star"] * p_k
            x_kp1 = state["x_k"] + s_k
            f_kp1 = line_search_results["phi_star"]
            g_kp1 = line_search_results["g_star"]
            y_k = g_kp1 - state["g_k"]

            state["old_old_fval"] = state["f_k"]
            state["converged"] = _norm(g_kp1, ord_=norm) < gtol
            state["x_k"] = x_kp1
            state["f_k"] = f_kp1
            state["g_k"] = g_kp1

            if state["converged"]:
                break

            rho_k = mnp.reciprocal(mnp.dot(y_k, s_k))
            sy_k = mnp.expand_dims(s_k, axis=1) * mnp.expand_dims(y_k, axis=0)
            term1 = rho_k * sy_k
            sy_k_2 = mnp.expand_dims(y_k, axis=1) * mnp.expand_dims(s_k, axis=0)
            term2 = rho_k * sy_k_2
            term3 = mnp.matmul(I - term1, state["H_k"])
            term4 = mnp.matmul(term3, I - term2)
            term5 = rho_k * (mnp.expand_dims(s_k, axis=1) * mnp.expand_dims(s_k, axis=0))
            H_kp1 = term4 + term5
            state["H_k"] = H_kp1

            # next iteration
            state["k"] = state["k"] + 1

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


class BFGSTrainOneStepCell(Cell):
    def __init__(self, network, optimizer, sens=1.0):
        super(BFGSTrainOneStepCell, self).__init__(auto_prefix=False)
        self.network = network
        self.network.set_grad()
        self.optimizer = optimizer
        self.weights = self.optimizer.parameters
        self.grad = C.GradOperation(get_by_list=True, sens_param=True)
        self.sens = sens
        self.reducer_flag = False
        self.grad_reducer = F.identity
        self.parallel_mode = _get_parallel_mode()
        self.reducer_flag = self.parallel_mode in (ParallelMode.DATA_PARALLEL, ParallelMode.HYBRID_PARALLEL)
        if self.reducer_flag:
            self.mean = _get_gradients_mean()
            self.degree = _get_device_num()
            if isinstance(self.optimizer, (nn.AdaSumByGradWrapCell, nn.AdaSumByDeltaWeightWrapCell)):
                from mindspore.communication.management import get_group_size, create_group, get_rank
                group_number = get_group_size() // 8
                self.degree = int(self.degree / group_number)
                group_list = [list(range(x * self.degree, (x + 1) * self.degree)) for x in range(group_number)]
                current_index = get_rank() // 8
                server_group_name = "allreduce_" + str(current_index)
                create_group(server_group_name, group_list[current_index])
                self.grad_reducer = DistributedGradReducer(self.weights, self.mean, self.degree,
                                                           group=server_group_name)
            else:
                self.grad_reducer = DistributedGradReducer(self.weights, self.mean, self.degree)

        self.bfgs = MinimizeBfgs(network, self.weights, self.sens)
        self.max_iter = 20
        self.tolerance_grad = 1e-7
        self.tolerance_change = 1e-9

    def construct(self, *inputs):
        weights = self.weights
        flatten_weights = flatten(weights)  # Flatten weights
        optimize_result = self.bfgs(flatten_weights, inputs, maxiter=self.max_iter, gtol=self.tolerance_grad)
        restore(optimize_result["x_k"], self.weights)  # Restore weights
        return optimize_result["f_k"]
