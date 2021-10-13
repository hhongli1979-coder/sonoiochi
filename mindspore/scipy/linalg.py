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
"""Linear algebra submodule"""


def block_diag(*arrs):
    """
    Create a block diagonal matrix from provided arrays.

    Given the inputs `A`, `B` and `C`, the output will have these
    Tensor arranged on the diagonal::

        [[A, 0, 0],
         [0, B, 0],
         [0, 0, C]]

    Args:
        A, B, C, ... (Tensor): array_like, up to 2-D
            Input Tensors.  A 1-D Tensor or array_like sequence of length `n` is
            treated as a 2-D Tensor with shape ``(1,n)``.

    Returns:
        D (Tesnor): Tensor with `A`, `B`, `C`, ... on the diagonal. `D` has
            the same dtype as `A`.

    Examples:
        >>> from mindspore.scipy.linalg import block_diag
        >>> A = [[1, 0],
        ...      [0, 1]]
        >>> B = [[3, 4, 5],
        ...      [6, 7, 8]]
        >>> C = [[7]]
        >>> P = np.zeros((2, 0), dtype='int32')
        >>> block_diag(A, B, C)
        [[1, 0, 0, 0, 0, 0],
         [0, 1, 0, 0, 0, 0],
         [0, 0, 3, 4, 5, 0],
         [0, 0, 6, 7, 8, 0],
         [0, 0, 0, 0, 0, 7]]
        >>> block_diag(A, P, B, C)
        [[1, 0, 0, 0, 0, 0],
         [0, 1, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0],
         [0, 0, 0, 0, 0, 0],
         [0, 0, 3, 4, 5, 0],
         [0, 0, 6, 7, 8, 0],
         [0, 0, 0, 0, 0, 7]]
        >>> block_diag(1.0, [2, 3], [[4, 5], [6, 7]])
        [[ 1.,  0.,  0.,  0.,  0.],
         [ 0.,  2.,  3.,  0.,  0.],
         [ 0.,  0.,  0.,  4.,  5.],
         [ 0.,  0.,  0.,  6.,  7.]]
    """


def cho_factor(a, lower=False, overwrite_a=False, check_finite=True):
    """
    Compute the Cholesky decomposition of a matrix, to use in cho_solve

    Returns a matrix containing the Cholesky decomposition,
    ``A = L L*`` or ``A = U* U`` of a Hermitian positive-definite matrix `a`.
    The return value can be directly used as the first parameter to cho_solve.

    .. warning::
        The returned matrix also contains random data in the entries not
        used by the Cholesky decomposition. If you need to zero these
        entries, use the function `cholesky` instead.

    Args:
        a : (M, M) array_like
            Matrix to be decomposed
        lower : bool, optional
            Whether to compute the upper or lower triangular Cholesky factorization
            (Default: upper-triangular)
        overwrite_a : bool, optional
            Whether to overwrite data in a (may improve performance)
        check_finite : bool, optional
            Whether to check that the input matrix contains only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        c : (M, M) Tensor
            Matrix whose upper or lower triangle contains the Cholesky factor
            of `a`. Other parts of the matrix contain random data.
        lower : bool
            Flag indicating whether the factor is in the lower or upper triangle

    Raises:
        LinAlgError
            Raised if decomposition fails.

    Examples:
        >>> from mindspore.scipy.linalg import cho_factor
        >>> A = np.array[[9, 3, 1, 5], [3, 7, 5, 1], [1, 5, 9, 2], [5, 1, 2, 6]])
        >>> c, low = cho_factor(A)
        >>> c
        [[3.        , 1.        , 0.33333333, 1.66666667],
         [3.        , 2.44948974, 1.90515869, -0.27216553],
         [1.        , 5.        , 2.29330749, 0.8559528 ],
         [5.        , 1.        , 2.        , 1.55418563]]
        >>> np.allclose(np.triu(c).T @ np. triu(c) - A, np.zeros((4, 4)))
        True
    """


def cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True):
    """Solve the linear equations Ax = b, given the Cholesky factorization of A.

    Args:
        (c, lower) : tuple, (Tensor, bool)
            Cholesky factorization of a, as given by cho_factor
        b : Tensor
            Right-hand side
        overwrite_b : bool, optional
            Whether to overwrite data in b (may improve performance)
        check_finite : bool, optional
            Whether to check that the input matrices contain only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        x : Tensor
            The solution to the system A x = b

    Examples:
        >>> from mindspore.scipy.linalg import cho_factor, cho_solve
        >>> A = np.array[[9, 3, 1, 5], [3, 7, 5, 1], [1, 5, 9, 2], [5, 1, 2, 6]])
        >>> c, low = cho_factor(A)
        >>> x = cho_solve((c, low), [1, 1, 1, 1])
        >>> np.allclose(A @ x - [1, 1, 1, 1], np.zeros(4))
        True
    """


def cholesky(a, lower=False, overwrite_a=False, check_finite=True):
    """
    Compute the Cholesky decomposition of a matrix.

    Returns the Cholesky decomposition, :math:`A = L L^*` or
    :math:`A = U^* U` of a Hermitian positive-definite matrix A.

    Args:
        a : (M, M) array_like
            Matrix to be decomposed
        lower : bool, optional
            Whether to compute the upper- or lower-triangular Cholesky
            factorization.  Default is upper-triangular.
        overwrite_a : bool, optional
            Whether to overwrite data in `a` (may improve performance).
        check_finite : bool, optional
            Whether to check that the input matrix contains only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        c : (M, M) Tensor
            Upper- or lower-triangular Cholesky factor of `a`.

    Raises:
        LinAlgError : if decomposition fails.

    Examples:
        >>> from mindspore.scipy.linalg import cholesky
        >>> a = np.array[[1,-2j],[2j,5]])
        >>> L = cholesky(a, lower=True)
        >>> L
        [[ 1.+0.j,  0.+0.j],
         [ 0.+2.j,  1.+0.j]]
        >>> L @ L.T.conj()
        [[ 1.+0.j,  0.-2.j],
         [ 0.+2.j,  5.+0.j]]
    """


def det(a, overwrite_a=False, check_finite=True):
    """
    Compute the determinant of a matrix

    The determinant of a square matrix is a value derived arithmetically
    from the coefficients of the matrix.

    The determinant for a 3x3 matrix, for example, is computed as follows::

        a    b    c
        d    e    f = A
        g    h    i

        det(A) = a*e*i + b*f*g + c*d*h - c*e*g - b*d*i - a*f*h

    Args:
        a (Tensor): (M, M) array_like
            A square matrix.
        overwrite_a (bool, optional): Allow overwriting data in a (may enhance performance).
        check_finite (bool, optional): Whether to check that the input matrix contains
            only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        det (float or complex): Determinant of `a`.

    Examples:
        >>> from mindspore.scipy import linalg
        >>> a = np.array[[1,2,3], [4,5,6], [7,8,9]])
        >>> linalg.det(a)
        0.0
        >>> a = np.array[[0,2,3], [4,5,6], [7,8,9]])
        >>> linalg.det(a)
        3.0
    """


def eigh(a, b=None, lower=True, eigvals_only=False, overwrite_a=False,
         overwrite_b=False, turbo=True, eigvals=None, _type=1,
         check_finite=True):
    """
    Solve a standard or generalized eigenvalue problem for a complex
    Hermitian or real symmetric matrix.

    Find eigenvalues Tensor ``w`` and optionally eigenvectors Tensor ``v`` of
    Tensor ``a``, where ``b`` is positive definite such that for every
    eigenvalue λ (i-th entry of w) and its eigenvector ``vi`` (i-th column of
    ``v``) satisfies::

                      a @ vi = λ * b @ vi
        vi.conj().T @ a @ vi = λ
        vi.conj().T @ b @ vi = 1

    In the standard problem, ``b`` is assumed to be the identity matrix.

    Args:
        a (Tensor): (M, M) Tensor
            A complex Hermitian or real symmetric matrix whose eigenvalues and
            eigenvectors will be computed.
        b (Tensor, optional): (M, M) Tensor
            A complex Hermitian or real symmetric definite positive matrix in.
            If omitted, identity matrix is assumed.
        lower (bool, optional): Whether the pertinent Tensor data is taken from
            the lower or upper triangle of ``a`` and, if applicable, ``b``. (Default: lower)
        eigvals_only (bool, optional): Whether to calculate only eigenvalues
            and no eigenvectors. (Default: both are calculated)
        _type (int, optional): For the generalized problems, this keyword specifies
            the problem type to be solved for ``w`` and ``v`` (only takes 1, 2, 3 as possible
            inputs)::

                1 =>     a @ v = w @ b @ v
                2 => a @ b @ v = w @ v
                3 => b @ a @ v = w @ v

            This keyword is ignored for standard problems.
        overwrite_a (bool, optional): Whether to overwrite data in ``a``
            (may improve performance). Default is False.
        overwrite_b (bool, optional): Whether to overwrite data in ``b``
            (may improve performance). Default is False.
        check_finite (bool, optional): Whether to check that the input matrices
            contain only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.
        turbo (bool, optional): use divide and conquer algorithm (faster but
            expensive in memory, only for generalized eigenvalue problem and
            if full set of eigenvalues are requested.). Has no significant
            effect if eigenvectors are not requested.
        eigvals (tuple, optional): Indexes of the smallest and largest (in ascending order)
            eigenvalues and corresponding eigenvectors to be returned: 0 <= lo <= hi <= M-1.
            If omitted, all eigenvalues and eigenvectors are returned.

    Returns:
        w (Tensor): (N,) Tensor, The N (1<=N<=M) selected eigenvalues, in ascending order,
            each repeated according to its multiplicity.
        v (Tensor): (M, N) Tensor, (if ``eigvals_only == False``)

    Raises:
        LinAlgError: If eigenvalue computation does not converge, an error occurred, or
            b matrix is not definite positive. Note that if input matrices are
            not symmetric or Hermitian, no error will be reported but results will
            be wrong.

    Examples:
        >>> from mindspore.scipy.linalg import eigh
        >>> A = np.array[[6, 3, 1, 5], [3, 0, 5, 1], [1, 5, 6, 2], [5, 1, 2, 2]])
        >>> w, v = eigh(A)
        >>> np.allclose(A @ v - v @ np.diag(w), np.zeros((4, 4)))
        True
    """


def expm(A, *, upper_triangular=False, max_squarings=16):
    """
    Compute the matrix exponential using Pade approximation.

    Args:
        A : (N, N) array_like or sparse matrix
            Matrix to be exponentiated.

    Returns:
        expm : (N, N) Tensor
            Matrix exponential of `A`.

    References:
        .. [1] Awad H. Al-Mohy and Nicholas J. Higham (2009)
               "A New Scaling and Squaring Algorithm for the Matrix Exponential."
               SIAM Journal on Matrix Analysis and Applications.
               31 (3). pp. 970-989. ISSN 1095-7162

    Examples:
        >>> from mindspore.scipy.linalg import expm, sinm, cosm

        Matrix version of the formula exp(0) = 1:

        >>> expm(np.zeros((2,2)))
        =[[ 1.,  0.],
        = [ 0.,  1.]])=

        Euler's identity (exp(i*theta) = cos(theta) + i*sin(theta))
        applied to a matrix:

        >>> a = np.array[[1.0, 2.0], [-1.0, 3.0]])
        >>> expm(1j*a)
        [[ 0.42645930+1.89217551j, -2.13721484-0.97811252j],
         [ 1.06860742+0.48905626j, -1.71075555+0.91406299j]]
        >>> cosm(a) + 1j*sinm(a)
        [[ 0.42645930+1.89217551j, -2.13721484-0.97811252j],
         [ 1.06860742+0.48905626j, -1.71075555+0.91406299j]]
    """


def expm_frechet(A, E, *, method=None, compute_expm=True):
    """
    Frechet derivative of the matrix exponential of A in the direction E.

    Args:
        A : (N, N) array_like
            Matrix of which to take the matrix exponential.
        E : (N, N) array_like
            Matrix direction in which to take the Frechet derivative.
        method : str, optional
            Choice of algorithm. Should be one of

            - `SPS` (default)
            - `blockEnlarge`

        compute_expm : bool, optional
            Whether to compute also `expm_A` in addition to `expm_frechet_AE`.
            Default is True.

    Returns:
        expm_A : Tensor
            Matrix exponential of A.
        expm_frechet_AE : ndarray
            Frechet derivative of the matrix exponential of A in the direction E.

        For ``compute_expm = False``, only `expm_frechet_AE` is returned.

    Examples:
        >>> import scipy.linalg
        >>> rng = np.random.default_rng()
        >>> A = rng.standard_normal((3, 3))
        >>> E = rng.standard_normal((3, 3))
        >>> expm_A, expm_frechet_AE = scipy.linalg.expm_frechet(A, E)
        >>> expm_A.shape, expm_frechet_AE.shape
        ((3, 3), (3, 3))

        >>> import scipy.linalg
        >>> rng = np.random.default_rng()
        >>> A = rng.standard_normal((3, 3))
        >>> E = rng.standard_normal((3, 3))
        >>> expm_A, expm_frechet_AE = scipy.linalg.expm_frechet(A, E)
        >>> M = np.zeros((6, 6))
        >>> M[:3, :3] = A; M[:3, 3:] = E; M[3:, 3:] = A
        >>> expm_M = scipy.linalg.expm(M)
        >>> np.allclose(expm_A, expm_M[:3, :3])
        True
        >>> np.allclose(expm_frechet_AE, expm_M[:3, 3:])
        True
    """


def inv(a, overwrite_a=False, check_finite=True):
    """
    Compute the inverse of a matrix.

    Args:
        a (Tensor): array_like
            Square matrix to be inverted.
        overwrite_a (bool, optional): Discard data in `a` (may improve performance).
            Default is False.
        check_finite (bool, optional): Whether to check that the input matrix contains
            only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        ainv (Tensor): Inverse of the matrix `a`.

    Raises:
        LinAlgError: If `a` is singular.
        ValueError: If `a` is not square, or not 2D.

    Examples:
        >>> from mindspore.scipy import linalg
        >>> a = np.array[[1., 2.], [3., 4.]])
        >>> linalg.inv(a)
        [[-2. ,  1. ],
         [ 1.5, -0.5]]
        >>> np.dot(a, linalg.inv(a))
        [[ 1.,  0.],
         [ 0.,  1.]]
    """


def lu(a, permute_l=False, overwrite_a=False, check_finite=True):
    """
    Compute pivoted LU decomposition of a matrix.

    The decomposition is::

        A = P L U

    where P is a permutation matrix, L lower triangular with unit
    diagonal elements, and U upper triangular.

    Args:
        a (Tensor): (M, N) Tensor to decompose
        permute_l (bool, optional): Perform the multiplication P*L (Default: do not permute)
        overwrite_a (bool, optional): Whether to overwrite data in a (may improve performance)
        check_finite (bool, optional):  Whether to check that the input matrix contains
            only finite numbers. Disabling may give a performance gain, but may result
            in problems (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        **(If permute_l == False)**

        p (Tensor): (M, M) Tensor, Permutation matrix
        l (Tensor): (M, K) Tensor, Lower triangular or trapezoidal matrix with unit diagonal.
            K = min(M, N)
        u (Tensor): (K, N) Tensor, Upper triangular or trapezoidal matrix

        **(If permute_l == True)**

        pl (Tensor): (M, K) Tensor, Permuted L matrix.
            K = min(M, N)
        u (Tensor): (K, N) Tensor, Upper triangular or trapezoidal matrix

    Examples:
        >>> from mindspore.scipy.linalg import lu
        >>> A = np.array[[2, 5, 8, 7], [5, 2, 2, 8], [7, 5, 6, 6], [5, 4, 4, 8]])
        >>> p, l, u = lu(A)
        >>> np.allclose(A - p @ l @ u, np.zeros((4, 4)))
        True
    """


def lu_factor(a, overwrite_a=False, check_finite=True):
    """
    Compute pivoted LU decomposition of a matrix.

    The decomposition is::

        A = P L U

    where P is a permutation matrix, L lower triangular with unit
    diagonal elements, and U upper triangular.

    Args:
        a (Tensor): (M, M) Tensor. Matrix to decompose
        overwrite_a (bool, optional): Whether to overwrite data in A (may increase performance)
        check_finite (bool, optional): Whether to check that the input matrix contains
            only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        lu (Tensor): (N, N) Tensor, Matrix containing U in its upper triangle,
            and L in its lower triangle. The unit diagonal elements of L are not stored.
        piv (Tensor): (N,) Tensor, Pivot indices representing the permutation matrix P:
            row i of matrix was interchanged with row piv[i].

    Examples:
        >>> from mindspore.scipy.linalg import lu_factor
        >>> A = np.array[[2, 5, 8, 7], [5, 2, 2, 8], [7, 5, 6, 6], [5, 4, 4, 8]])
        >>> lu, piv = lu_factor(A)
        >>> piv
        [2, 2, 3, 3]

        >>> piv_py = [2, 0, 3, 1]
        >>> L, U = np.tril(lu, k=-1) + np.eye(4), np.triu(lu)
        >>> np.allclose(A[piv_py] - L @ U, np.zeros((4, 4)))
        True
    """


def lu_solve(lu_and_piv, b, trans=0, overwrite_b=False, check_finite=True):
    """Solve an equation system, a x = b, given the LU factorization of a

    Args:
        (lu, piv)
            Factorization of the coefficient matrix a, as given by lu_factor
        b : Tensor
            Right-hand side
        trans : {0, 1, 2}, optional
            Type of system to solve:

            =====  =========
            trans  system
            =====  =========
            0      a x   = b
            1      a^T x = b
            2      a^H x = b
            =====  =========
        overwrite_b : bool, optional
            Whether to overwrite data in b (may increase performance)
        check_finite : bool, optional
            Whether to check that the input matrices contain only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        x : Tensor
            Solution to the system

    Examples:
        >>> from mindspore.scipy.linalg import lu_factor, lu_solve
        >>> A = np.array[[2, 5, 8, 7], [5, 2, 2, 8], [7, 5, 6, 6], [5, 4, 4, 8]])
        >>> b = np.array[1, 1, 1, 1])
        >>> lu, piv = lu_factor(A)
        >>> x = lu_solve((lu, piv), b)
        >>> np.allclose(A @ x - b, np.zeros((4,)))
        True
    """


def qr(a, overwrite_a=False, lwork=None, mode="full", pivoting=False,
       check_finite=True):
    """
    Compute QR decomposition of a matrix.

    Calculate the decomposition ``A = Q R`` where Q is unitary/orthogonal
    and R upper triangular.

    Args:
        a : (M, N) array_like
            Matrix to be decomposed
        overwrite_a : bool, optional
            Whether data in `a` is overwritten (may improve performance if
            `overwrite_a` is set to True by reusing the existing input data
            structure rather than creating a new one.)
        lwork : int, optional
            Work Tensor size, lwork >= a.shape[1]. If None or -1, an optimal size
            is computed.
        mode : {'full', 'r', 'economic', 'raw'}, optional
            Determines what information is to be returned: either both Q and R
            ('full', default), only R ('r') or both Q and R but computed in
            economy-size ('economic', see Notes). The final option 'raw'
            (added in SciPy 0.11) makes the function return two matrices
            (Q, TAU) in the internal format used by LAPACK.
        pivoting : bool, optional
            Whether or not factorization should include pivoting for rank-revealing
            qr decomposition. If pivoting, compute the decomposition
            ``A P = Q R`` as above, but where P is chosen such that the diagonal
            of R is non-increasing.
        check_finite : bool, optional
            Whether to check that the input matrix contains only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns
        Q : float or complex Tensor
            Of shape (M, M), or (M, K) for ``mode='economic'``. Not returned
            if ``mode='r'``.
        R : float or complex Tensor
            Of shape (M, N), or (K, N) for ``mode='economic'``. ``K = min(M, N)``.
        P : int Tensor
            Of shape (N,) for ``pivoting=True``. Not returned if
            ``pivoting=False``.

    Raises:
        LinAlgError
            Raised if decomposition fails

    Examples:
        >>> from mindspore.scipy import linalg
        >>> rng = np.random.default_rng()
        >>> a = rng.standard_normal((9, 6))

        >>> q, r = linalg.qr(a)
        >>> np.allclose(a, np.dot(q, r))
        True
        >>> q.shape, r.shape
        ((9, 9), (9, 6))

        >>> r2 = linalg.qr(a, mode='r')
        >>> np.allclose(r, r2)
        True

        >>> q3, r3 = linalg.qr(a, mode='economic')
        >>> q3.shape, r3.shape
        ((9, 6), (6, 6))

        >>> q4, r4, p4 = linalg.qr(a, pivoting=True)
        >>> d = np.abs(np.diag(r4))
        >>> np.all(d[1:] <= d[:-1])
        True
        >>> np.allclose(a[:, p4], np.dot(q4, r4))
        True
        >>> q4.shape, r4.shape, p4.shape
        ((9, 9), (9, 6), (6,))

        >>> q5, r5, p5 = linalg.qr(a, mode='economic', pivoting=True)
        >>> q5.shape, r5.shape, p5.shape
        ((9, 6), (6, 6), (6,))
    """


def solve(a, b, sym_pos=False, lower=False, overwrite_a=False, overwrite_b=False,
          debug=False, check_finite=True):
    """
    Solves the linear equation set ``a * x = b`` for the unknown ``x``
    for square ``a`` matrix.

    The datatype of the Tensor define which solver is called regardless
    of the values. In other words, even when the complex Tensor entries have
    precisely zero imaginary parts, the complex solver will be called based
    on the data type of the Tensor.

    Args:
        a : (N, N) array_like
            Square input data
        b : (N, NRHS) array_like
            Input data for the right hand side.
        sym_pos : bool, optional
            Assume `a` is symmetric and positive definite. This key is deprecated.
            The functionality is the same. It will be removed in the future.
        lower : bool, optional
            If True, only the data contained in the lower triangle of `a`. Default
            is to use upper triangle. (ignored for ``'gen'``)
        overwrite_a : bool, optional
            Allow overwriting data in `a` (may enhance performance).
            Default is False.
        overwrite_b : bool, optional
            Allow overwriting data in `b` (may enhance performance).
            Default is False.
        check_finite : bool, optional
            Whether to check that the input matrices contain only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

    Returns:
        x : (N, NRHS) Tensor
            The solution Tensor.

    Raises:
        ValueError
            If size mismatches detected or input a is not square.
        LinAlgError
            If the matrix is singular.
        LinAlgWarning
            If an ill-conditioned input a is detected.

    Examples:
        Given `a` and `b`, solve for `x`:

        >>> a = np.array[[3, 2, 0], [1, -1, 0], [0, 5, 1]])
        >>> b = np.array[2, 4, -1])
        >>> from mindspore.scipy import linalg
        >>> x = linalg.solve(a, b)
        >>> x
        [ 2., -2.,  9.]
        >>> np.dot(a, x) == b
        [ True,  True,  True]
    """


def solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False,
                     overwrite_b=False, debug=None, check_finite=True):
    """
    Solve the equation `a x = b` for `x`, assuming a is a triangular matrix.

    Args:
        a : (M, M) array_like
            A triangular matrix
        b : (M,) or (M, N) array_like
            Right-hand side matrix in `a x = b`
        lower : bool, optional
            Use only data contained in the lower triangle of `a`.
            Default is to use upper triangle.
        trans : {0, 1, 2, 'N', 'T', 'C'}, optional
            Type of system to solve:

            ========  =========
            trans     system
            ========  =========
            0 or 'N'  a x  = b
            1 or 'T'  a^T x = b
            2 or 'C'  a^H x = b
            ========  =========
        unit_diagonal : bool, optional
            If True, diagonal elements of `a` are assumed to be 1 and
            will not be referenced.
        overwrite_b : bool, optional
            Allow overwriting data in `b` (may enhance performance)
        check_finite : bool, optional
            Whether to check that the input matrices contain only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.

        Returns:
        x : (M,) or (M, N) Tensor
            Solution to the system `a x = b`.  Shape of return matches `b`.

    Raises:
        LinAlgError
            If `a` is singular

    Examples:
        Solve the lower triangular system a x = b, where::

                 [3  0  0  0]       [4]
            a =  [2  1  0  0]   b = [2]
                 [1  0  1  0]       [4]
                 [1  1  1  1]       [2]

        >>> from mindspore.scipy.linalg import solve_triangular
        >>> a = np.array[[3, 0, 0, 0], [2, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]])
        >>> b = np.array[4, 2, 4, 2])
        >>> x = solve_triangular(a, b, lower=True)
        >>> x
        [ 1.33333333, -0.66666667,  2.66666667, -1.33333333]
        >>> a.dot(x)  # Check the result
        [ 4.,  2.,  4.,  2.]
    """


def svd(a, full_matrices=True, compute_uv=True, overwrite_a=False,
        check_finite=True, lapack_driver='gesdd'):
    """
    Singular Value Decomposition.

    Factorizes the matrix `a` into two unitary matrices ``U`` and ``Vh``, and
    a 1-D Tensor ``s`` of singular values (real, non-negative) such that
    ``a == U @ S @ Vh``, where ``S`` is a suitably shaped matrix of zeros with
    main diagonal ``s``.

    Args:
        a : (M, N) array_like
            Matrix to decompose.
        full_matrices : bool, optional
            If True (default), `U` and `Vh` are of shape ``(M, M)``, ``(N, N)``.
            If False, the shapes are ``(M, K)`` and ``(K, N)``, where
            ``K = min(M, N)``.
        compute_uv : bool, optional
            Whether to compute also ``U`` and ``Vh`` in addition to ``s``.
            Default is True.
        overwrite_a : bool, optional
            Whether to overwrite `a`; may improve performance.
            Default is False.
        check_finite : bool, optional
            Whether to check that the input matrix contains only finite numbers.
            Disabling may give a performance gain, but may result in problems
            (crashes, non-termination) if the inputs do contain infinities or NaNs.
        lapack_driver : {'gesdd', 'gesvd'}, optional
            Whether to use the more efficient divide-and-conquer approach
            (``'gesdd'``) or general rectangular approach (``'gesvd'``)
            to compute the SVD. MATLAB and Octave use the ``'gesvd'`` approach.
            Default is ``'gesdd'``.

            .. versionadded:: 0.18

    Returns:
        U : Tensor
            Unitary matrix having left singular vectors as columns.
            Of shape ``(M, M)`` or ``(M, K)``, depending on `full_matrices`.
        s : Tensor
            The singular values, sorted in non-increasing order.
            Of shape (K,), with ``K = min(M, N)``.
        Vh : Tensor
            Unitary matrix having right singular vectors as rows.
            Of shape ``(N, N)`` or ``(K, N)`` depending on `full_matrices`.

        For ``compute_uv=False``, only ``s`` is returned.

    Raises:
        LinAlgError
            If SVD computation does not converge.

    Examples:
        >>> from mindspore.scipy import linalg
        >>> from numpy.random import default_rng
        >>> rng = default_rng()
        >>> m, n = 9, 6
        >>> a = rng.standard_normal((m, n)) + 1.j*rng.standard_normal((m, n))
        >>> U, s, Vh = linalg.svd(a)
        >>> U.shape,  s.shape, Vh.shape
        ((9, 9), (6,), (6, 6))

        Reconstruct the original matrix from the decomposition:

        >>> sigma = np.zeros((m, n))
        >>> for i in range(min(m, n)):
        ...     sigma[i, i] = s[i]
        >>> a1 = np.dot(U, np.dot(sigma, Vh))
        >>> np.allclose(a, a1)
        True

        Alternatively, use ``full_matrices=False`` (notice that the shape of
        ``U`` is then ``(m, n)`` instead of ``(m, m)``):

        >>> U, s, Vh = linalg.svd(a, full_matrices=False)
        >>> U.shape, s.shape, Vh.shape
        ((9, 6), (6,), (6, 6))
        >>> S = np.diag(s)
        >>> np.allclose(a, np.dot(U, np.dot(S, Vh)))
        True

        >>> s2 = linalg.svd(a, compute_uv=False)
        >>> np.allclose(s, s2)
        True
    """


def tril(m, k=0):
    """
    Make a copy of a matrix with elements above the kth diagonal zeroed.

    Args:
        m : array_like
            Matrix whose elements to return
        k : int, optional
            Diagonal above which to zero elements.
            `k` == 0 is the main diagonal, `k` < 0 subdiagonal and
            `k` > 0 superdiagonal.

    Returns:
        tril : Tensor
            Return is the same shape and type as `m`.

    Examples:
        >>> from mindspore.scipy.linalg import tril
        >>> tril([[1,2,3],[4,5,6],[7,8,9],[10,11,12]], -1)
        [[ 0,  0,  0],
         [ 4,  0,  0],
         [ 7,  8,  0],
         [10, 11, 12]]
    """


def triu(m, k=0):
    """
    Make a copy of a matrix with elements below the kth diagonal zeroed.

    Args:
        m : array_like
            Matrix whose elements to return
        k : int, optional
            Diagonal below which to zero elements.
            `k` == 0 is the main diagonal, `k` < 0 subdiagonal and
            `k` > 0 superdiagonal.

    Returns:
        triu : Tensor
            Return matrix with zeroed elements below the kth diagonal and has
            same shape and type as `m`.

    Examples:
        >>> from mindspore.scipy.linalg import triu
        >>> triu([[1,2,3],[4,5,6],[7,8,9],[10,11,12]], -1)
        [[ 1,  2,  3],
         [ 4,  5,  6],
         [ 0,  8,  9],
         [ 0,  0, 12]]
    """
