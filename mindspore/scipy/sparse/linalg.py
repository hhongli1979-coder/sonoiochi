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
"""Sparse linear algebra submodule"""
from mindspore.common import Tensor


def cg(A, b, x0=None, *, tol=1e-5, atol=0.0, maxiter=None, M=None) -> (Tensor, None):
    """Use Conjugate Gradient iteration to solve ``Ax = b``.

    The numerics of MindSpore's ``cg`` should exact match SciPy's ``cg`` (up to
    numerical precision).

    Derivatives of ``cg`` are implemented via implicit differentiation with
    another ``cg`` solve, rather than by differentiating *through* the solver.
    They will be accurate only if both solves converge.

    Args:
        A (Tensor or function): 2D Tensor or function that calculates the linear
            map (matrix-vector product) ``Ax`` when called like ``A(x)``.
            ``A`` must return Tensor with the same structure and shape as its argument.
        b : Tensor
            Right hand side of the linear system representing a single vector. Can be
            stored as a Tensor.

    Returns:
        x : Tensor
            The converged solution. Has the same structure as ``b``.
        info : None
            Placeholder for convergence information. In the future, MindSpore will report
            the number of iterations when convergence is not achieved, like SciPy.

    Other Parameters:
        x0 : Tensor
            Starting guess for the solution. Must have the same structure as ``b``.
        tol, atol : float, optional
            Tolerances for convergence, ``norm(residual) <= max(tol*norm(b), atol)``.
            We do not implement SciPy's "legacy" behavior, so MindSpore's tolerance will
            differ from SciPy unless you explicitly pass ``atol`` to SciPy's ``cg``.
        maxiter : int
            Maximum number of iterations.  Iteration will stop after maxiter
            steps even if the specified tolerance has not been achieved.
        M : Tensor
            Preconditioner for A.  The preconditioner should approximate the
            inverse of A.  Effective preconditioning dramatically improves the
            rate of convergence, which implies that fewer iterations are needed
            to reach a given error tolerance.
    """


def gmres(A, b, x0=None, *, tol=1e-5, atol=0.0, restart=20, maxiter=None,
          M=None, solve_method='batched') -> (Tensor, int):
    """
    GMRES solves the linear system A x = b for x, given A and b.

    A is specified as a function performing A(vi) -> vf = A @ vi, and in principle
    need not have any particular special properties, such as symmetry. However,
    convergence is often slow for nearly symmetric operators.

    Args:
        A (Tensor or function): 2D Tensor or function that calculates the linear
            map (matrix-vector product) ``Ax`` when called like ``A(x)``.
            ``A`` must return Tensor with the same structure and shape as its argument.
        b (Tensor): Right hand side of the linear system representing a single vector.
            Can be stored as a Tensor

    Returns:
        x (Tensor): The converged solution. Has the same structure as ``b``.
        info (None): Placeholder for convergence information. In the future, MindSpore
            will report the number of iterations when convergence is not achieved, like SciPy.

    Other Parameters:
        x0 (Tensor, optional): Starting guess for the solution. Must have the same structure
            as ``b``. If this is unspecified, zeroes are used.
        tol, atol (float, optional): Tolerances for convergence,
            ``norm(residual) <= max(tol*norm(b), atol)``. We do not implement SciPy's
            "legacy" behavior, so MindSpore's tolerance will differ from SciPy unless you
            explicitly pass ``atol`` to SciPy's ``gmres``.
        restart (integer, optional): Size of the Krylov subspace ("number of iterations")
            built between restarts. GMRES works by approximating the true solution x as its
            projection into a Krylov space of this dimension - this parameter
            therefore bounds the maximum accuracy achievable from any guess
            solution. Larger values increase both number of iterations and iteration
            cost, but may be necessary for convergence. The algorithm terminates
            early if convergence is achieved before the full subspace is built.
            Default is 20.
        maxiter (integer): Maximum number of times to rebuild the size-``restart``
            Krylov space starting from the solution found at the last iteration. If GMRES
            halts or is very slow, decreasing this parameter may help.
            Default is infinite.
        M (Tensor): Preconditioner for A.  The preconditioner should approximate the
            inverse of A.  Effective preconditioning dramatically improves the
            rate of convergence, which implies that fewer iterations are needed
            to reach a given error tolerance.
        solve_method ('incremental' or 'batched'): The 'incremental' solve method
            builds a QR decomposition for the Krylov subspace incrementally during
            the GMRES process using Givens rotations.
            This improves numerical stability and gives a free estimate of the
            residual norm that allows for early termination within a single "restart".
            In contrast, the 'batched' solve method solves the least squares problem
            from scratch at the end of each GMRES iteration. It does not allow for
            early termination, but has much less overhead on GPUs.

    Examples:
        >>> from mindspore.scipy.sparse import csc_matrix
        >>> from mindspore.scipy.sparse.linalg import gmres
        >>> from mindspore.numpy as np
        >>> A = csc_matrix([[3, 2, 0], [1, -1, 0], [0, 5, 1]], dtype=np.float32)
        >>> b = np.array([2, 4, -1], dtype=np.float32)
        >>> x, exitCode = gmres(A, b)
        >>> print(exitCode)            # 0 indicates successful convergence
        0
        >>> np.allclose(A.dot(x), b)
        True
    """


def bicgstab(A, b, x0=None, *, tol=1e-5, atol=0.0, maxiter=None, M=None):
    """Use Bi-Conjugate Gradient Stable iteration to solve ``Ax = b``.

    The numerics of MindSpore's ``bicgstab`` should exact match SciPy's
    ``bicgstab`` (up to numerical precision).

    As with ``cg``, derivatives of ``bicgstab`` are implemented via implicit
    differentiation with another ``bicgstab`` solve, rather than by
    differentiating *through* the solver. They will be accurate only if
    both solves converge.

    Args:
        A (function): 2D Tensor or function that calculates the linear
            map (matrix-vector product) ``Ax`` when called like ``A(x)``.
            ``A`` must return Tensor with the same structure and shape as its argument.
        b : Tensor
            Right hand side of the linear system representing a single vector. Can be
            stored as a Tensor.

    Returns:
        x : Tensor
            The converged solution. Has the same structure as ``b``.
        info : None
            Placeholder for convergence information. In the future, MindSpore will report
            the number of iterations when convergence is not achieved, like SciPy.

    Other Parameters:
        x0 : Tensor
            Starting guess for the solution. Must have the same structure as ``b``.
        tol, atol : float, optional
            Tolerances for convergence, ``norm(residual) <= max(tol*norm(b), atol)``.
            We do not implement SciPy's "legacy" behavior, so MindSpore's tolerance will
            differ from SciPy unless you explicitly pass ``atol`` to SciPy's ``cg``.
        maxiter : integer
            Maximum number of iterations.  Iteration will stop after maxiter
            steps even if the specified tolerance has not been achieved.
        M : Tensor
            Preconditioner for A.  The preconditioner should approximate the
            inverse of A.  Effective preconditioning dramatically improves the
            rate of convergence, which implies that fewer iterations are needed
            to reach a given error tolerance.
    """
