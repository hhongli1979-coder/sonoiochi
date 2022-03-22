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

from ... import nn
from ... import numpy as mnp
from ...common import Tensor

from .line_search import LineSearch
from ..utils import _to_scalar, _to_tensor, grad, _norm


class LBFGSResults(NamedTuple):
    """Results from L-BFGS optimization

    Parameters:
      converged (bool): True if minimization converged
      failed (bool): True if non-zero status and not converged
      k (int): integer number of iterations of the main loop (optimisation steps)
      nfev (int): integer total number of objective evaluations performed.
      ngev (int): integer total number of jacobian evaluations
      x_k (Tensor): array containing the last argument value found during the search. If
        the search converged, then this value is the argmin of the objective
        function.
      f_k (float): array containing the value of the objective function at `x_k`. If the
        search converged, then this is the (local) minimum of the objective
        function.
      g_k (Tensor): array containing the gradient of the objective function at `x_k`. If
        the search converged the l2-norm of this tensor should be below the
        tolerance.
      status(int): integer describing the status:
        0 = nominal  ,  1 = max iters reached  ,  2 = max fun evals reached
        3 = max grad evals reached  ,  4 = insufficient progress (ftol)
        5 = line search failed
      line_search_status (int): integer describing the end status of the last line search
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
    line_search_status: int
