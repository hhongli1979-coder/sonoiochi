# Copyright 2020-2022 Huawei Technologies Co., Ltd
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
"""Stub Tensor implementation."""
from typing import Tuple, Union

from functools import reduce
from mindspore import log as logger
from mindspore.common.tensor import Tensor
from mindspore.common.dtype import type_size_in_bytes
from mindspore.common import dtype as mstype
from mindspore.common.sparse_tensor import CSRTensor, COOTensor
from mindspore.common._register_for_tensor import tensor_operator_registry
from mindspore._checkparam import Validator as validator
from mindspore._c_expression import Tensor as Tensor_


class StubTensor(Tensor):
    """stub tensor for async op run."""

    def __init__(self, stub):
        Tensor.__init__(self, internal=True)
        self.stub = stub

    def __repr__(self):
        self.stub_sync()
        return super().__repr__()

    def __str__(self):
        self.stub_sync()
        return super().__str__()

    def __setitem__(self, index, value):
        self.stub_sync()
        return super().__setitem__(index, value)

    @property
    def shape(self):
        """shape stub."""
        if self.stub:
            return self.stub.get_shape()
        return super().shape

    @property
    def dtype(self):
        """dtype stub."""
        if self.stub:
            return self.stub.get_dtype()
        return super().dtype

    @property
    def size(self):
        """size stub."""
        shape = self.shape
        return reduce((lambda x, y: x * y), shape) if shape else 1

    @property
    def itemsize(self):
        """itemsize stub."""
        return type_size_in_bytes(self.dtype)

    @property
    def nbytes(self):
        """nbytes stub."""
        return self.size * self.itemsize

    @property
    def ndim(self):
        """ndim stub."""
        return len(self.shape)

    @property
    def strides(self):
        """strides stub."""
        self.stub_sync()
        return super().strides

    @property
    def has_init(self):
        """has_init stub."""
        self.stub_sync()
        return super().has_init

    def ndim(self):
        """dim stub."""
        return self.ndim
    
    def stub_sync(self):
        """data sync to get real tensor"""
        if self.stub:
            val = self.stub.get_value()
            Tensor_.__init__(self, val)
            self.stub = None

    def ndimension(self):
        r"""
        Alias for :func:`mindspore.Tensor.ndim`.
        """
        return self.ndim

    def asnumpy(self):
        """api stub."""
        self.stub_sync()
        return super().asnumpy()

    def is_persistent_data(self):
        """
        For details, please refer to :`mindspore.common.tensor.is_persistent_data`.
        """
        self.stub_sync()
        super().is_persistent_data()

    def asnumpy_of_slice_persistent_data(self, param_key, slice_index):
        """
        For details, please refer to :`mindspore.common.tensor.asnumpy_of_slice_persistent_data`.
        """
        self.stub_sync()
        return super().asnumpy_of_slice_persistent_data(param_key, slice_index)

    def slice_num_of_persistent_data(self):
        """
        For details, please refer to :`mindspore.common.tensor.slice_num_of_persistent_data`.
        """
        self.stub_sync()
        return super().slice_num_of_persistent_data()

    def slice_shape_of_persistent_data(self):
        """
        For details, please refer to :`mindspore.common.tensor.slice_shape_of_persistent_data`.
        """
        self.stub_sync()
        return super().slice_shape_of_persistent_data()

    def flush_from_cache(self):
        """
        For details, please refer to :`mindspore.common.tensor.flush_from_cache`.
        """
        self.stub_sync()
        super().flush_from_cache()


class StubCSRTensor(CSRTensor):
    def __init__(self, stub):
        "Init StubCSRTensor"
        CSRTensor.__init__(self)
        self.stub = stub
        self.csrtensor = None

    def __repr__(self):
        return self.data().__repr__()

    def __mul__(self, other):
        return tensor_operator_registry.get('csr_mul')(self.data(), other)

    def __div__(self, other):
        return tensor_operator_registry.get('csr_div')(self.data(), other)

    def __truediv__(self, other):
        return self.__div__(other)

    def __neg__(self):
        return CSRTensor(self.indptr, self.indices, -self.values, self.shape)

    def __add__(self, other):
        if not self.shape == other.shape:
            raise ValueError("Input tensors should have the same shape.")
        if isinstance(other, CSRTensor):
            return tensor_operator_registry.get('csr_add')(
                self.data(), other, Tensor(1, self.values.dtype), Tensor(1, self.values.dtype))
        raise TypeError("CSRTensor add with %s is not supported." % type(other))

    def __sub__(self, other):
        if not self.shape == other.shape:
            raise ValueError("Input tensors should have the same shape.")
        if isinstance(other, CSRTensor):
            return tensor_operator_registry.get('csr_add')(
                self.data(), other, Tensor(1, self.values.dtype), Tensor(-1, self.values.dtype))
        raise TypeError("CSRTensor subtract with %s is not supported." % type(other))

    @property
    def indptr(self) -> Tensor:
        """Return CSRTensor's row indices pointers."""
        return Tensor(self.data().indptr)

    @property
    def indices(self) -> Tensor:
        """Return CSRTensor's column indices."""
        return Tensor(self.data().indices)

    @property
    def values(self) -> Tensor:
        """Return CSRTensor's non-zero values."""
        return Tensor(self.data().values)

    @property
    def shape(self) -> Tuple[int, ...]:
        """Return CSRTensor's shape."""
        return self.data().shape

    @property
    def dtype(self) -> mstype:
        """Return the dtype of the values of CSRTensor (:class:`mindspore.dtype`)."""
        if self.csrtensor is not None:
            return self.csrtensor.dtype
        return self.stub.get_dtype()

    @property
    def size(self) -> int:
        """Return the number of non-zero values."""
        return self.data().size

    @property
    def itemsize(self) -> int:
        """Return the length of one tensor element in bytes."""
        return self.values.itemsize

    @property
    def ndim(self) -> int:
        """Return the number of tensor dimensions."""
        return len(self.shape)

    def to_tuple(self) -> Tuple[Tensor, Tensor, Tensor, Tuple[int, ...]]:
        return self.indptr, self.indices, self.values, self.shape

    def to_coo(self) -> COOTensor:
        if self.ndim != 2:
            raise ValueError("Currently only support 2-D CSRTensor when converting to COOTensor.")
        row_indices = tensor_operator_registry.get("csr2coo")(self.indptr, self.values.shape[0])
        coo_indices = tensor_operator_registry.get("stack")((row_indices, self.indices), 1)
        return COOTensor(coo_indices, self.values, self.shape)

    def to_dense(self) -> Tensor:
        return tensor_operator_registry.get("csr_to_dense")(self.data())

    def astype(self, dtype: mstype) -> CSRTensor:
        data = self.values.astype(dtype)
        return CSRTensor(self.indptr, self.indices, data, self.shape)

    def mv(self, dense_vector: Tensor) -> Tensor:
        validator.check_value_type('dense_vector', dense_vector, (Tensor_,), 'CSRTensor.mv')
        return tensor_operator_registry.get("csr_mv")(self.data(), dense_vector)

    def mm(self, matrix: Union[Tensor, CSRTensor]) -> Union[Tensor, CSRTensor]:
        if isinstance(matrix, CSRTensor):
            return tensor_operator_registry.get("csr_mm")(self, matrix)
        validator.check_value_type('matrix', matrix, (Tensor_,), 'CSRTensor.mm')
        return tensor_operator_registry.get("csr_mm_akg")()(self.indptr, self.indices, self.values,
                                                            self.shape, matrix)

    def sum(self, axis: int) -> Tensor:
        return tensor_operator_registry.get("csr_reduce_sum")(self.data(), axis)

    def abs(self) -> CSRTensor:
        data = self.values.abs()
        return CSRTensor(self.indptr, self.indices, data, self.shape)

    def add(self, b: CSRTensor, alpha: Tensor, beta: Tensor) -> CSRTensor:
        return tensor_operator_registry.get('csr_add')(self.data(), b, alpha, beta)


class StubCOOTensor(COOTensor):
    def __init__(self, stub):
        """Init StubCOOTensor"""
        COOTensor.__init__(self)
        self.stub = stub
        self.cootensor = None

    def __repr__(self):
        """Avoid PyTest Segfault when COOTensor is not initialized."""
        if self.init_finished:
            return COOTensor.__repr__(self)
        return ''

    def __neg__(self):
        return COOTensor(self.indices, -self.values, self.shape)

    def __add__(self, other):
        if not self.shape == other.shape:
            raise ValueError("Input tensors should have the same shape.")
        if isinstance(other, Tensor):
            return tensor_operator_registry.get("tensor_scatter_add")(other, self.indices, self.values)
        if isinstance(other, COOTensor):
            return tensor_operator_registry.get('coo_add')(self.data(), other, Tensor(0, self.values.dtype))
        raise TypeError("COOTensor add with %s is not supported." % type(other))

    def __sub__(self, other):
        if not self.shape == other.shape:
            raise ValueError("Input tensors should have the same shape.")
        if isinstance(other, Tensor):
            return tensor_operator_registry.get("tensor_scatter_add")(-other, self.indices, self.values)
        if isinstance(other, COOTensor):
            return tensor_operator_registry.get('coo_add')(
                self, -other, Tensor(0, self.values.dtype))
        raise TypeError("COOTensor subtract with %s is not supported." % type(other))

    def __mul__(self, other):
        if not self.shape == other.shape:
            raise ValueError("Input tensors should have the same shape.")
        if isinstance(other, Tensor):
            other_values = tensor_operator_registry.get("gather_nd")(other, self.indices)
            return COOTensor(self.indices, self.values * other_values, self.shape)
        raise TypeError("COOTensor multiply with %s is not supported." % type(other))

    def __div__(self, other):
        if not self.shape == other.shape:
            raise ValueError("Input tensors should have the same shape.")
        if isinstance(other, Tensor):
            logger.warning("For sparse divide, zero values in the dense tensor are ignored.")
            other_values = tensor_operator_registry.get("gather_nd")(other, self.indices)
            return COOTensor(self.indices, self.values / other_values, self.shape)
        raise TypeError("COOTensor divide with %s is not supported." % type(other))

    def __truediv__(self, other):
        return self.__div__(other)

    @property
    def indices(self) -> Tensor:
        """Return COOTensor's indices."""
        return Tensor(self.data().indices)

    @property
    def values(self) -> Tensor:
        """Return COOTensor's non-zero values."""
        return Tensor(self.data().values)

    @property
    def shape(self) -> Tuple[int, ...]:
        """Return COOTensor's shape."""
        return self._shape

    @property
    def dtype(self) -> mstype:
        """Return the dtype of the values of COOTensor (:class:`mindspore.dtype`)."""
        return self.data().dtype

    @property
    def size(self) -> int:
        """Return the number of non-zero values."""
        return self.values.size

    @property
    def itemsize(self) -> int:
        """Return the length of one tensor element in bytes."""
        return self.values.itemsize

    @property
    def ndim(self) -> int:
        """Return the number of tensor dimensions."""
        return len(self.shape)

    def coalesce(self) -> COOTensor:
        shape = Tensor(self.shape)
        res_indices, res_values, _ = tensor_operator_registry.get("coalesce")(self.indices.transpose(),
                                                                              self.values, shape)
        return COOTensor(res_indices.transpose(), res_values, self.shape)

    def to_csr(self) -> CSRTensor:
        row_indices = self.indices[:, 0]
        col_indices = self.indices[:, 1]
        idx_dtype = self.indices.dtype
        row_indices, sort_idx = tensor_operator_registry.get("sort")(
            row_indices.astype(mstype.float32))
        row_indices = row_indices.astype(idx_dtype)
        col_indices = col_indices[sort_idx]
        values = self.values[sort_idx]
        indptr = tensor_operator_registry.get("coo2csr")(row_indices, self.shape[0])
        return CSRTensor(indptr, col_indices, values, self.shape)

    def to_dense(self) -> Tensor:
        zeros_tensor = tensor_operator_registry.get("zeros")(self.shape, self.values.dtype)
        return tensor_operator_registry.get("tensor_scatter_add")(
            zeros_tensor, self.indices, self.values)

    def astype(self, dtype: mstype) -> COOTensor:
        data = self.values.astype(dtype)
        return COOTensor(self.indices, data, self.shape)

    def to_tuple(self) -> Tuple[Tensor, Tensor, Tuple[int, ...]]:
        return self.indices, self.values, self.shape

    def abs(self) -> COOTensor:
        data = self.values.abs()
        return COOTensor(self.indices, data, self.shape)

    def add(self, other: COOTensor, thresh: Tensor) -> COOTensor:
        return tensor_operator_registry.get('coo_add')(self, other, thresh)


class StubTuple(tuple):
    """tuple that may contain stub tensor for async op run."""

    def __new__(cls, stub_tuple):
        """Do some pre-process before creating StubTuple

        Args:
            stub_tuple (tuple): a tuple of c_expression object that may contain `StubNode`

        Returns:
            StubTuple: a tuple of python object, in which `StubNode` is converted to `StubTensor`
        """
        new_tuple = StubTuple._dfs_convert_stubnode(stub_tuple)
        ret = super(StubTuple, cls).__new__(cls, new_tuple)
        return ret

    @staticmethod
    def _is_c_expression_stubnode(node):
        """Currently we just simply use the function that defined in `py::class_<StubNode>`"""
        return hasattr(node, "get_value")

    @staticmethod
    def _dfs_convert_stubnode(node):
        if isinstance(node, (tuple, list)):
            res = [StubTuple._dfs_convert_stubnode(o) for o in node]
            return type(node)(res)
        if StubTuple._is_c_expression_stubnode(node):
            # Identify and handle CSR/COO/ROW Tensor here, we can use `_stub_map`
            return StubTensor(node)
        return node


_stub_map = [
    StubTensor,
    StubTensor,  # CSR_TENSOR
    StubTensor,  # COO_TENSOR
    StubTensor,  # ROW_TENSOR
    StubTuple,
]


def _convert_stub(stub_type, stub):
    """convert stub node to stub tensor."""
    if stub_type >= len(_stub_map):  # obj that already convert in c++, e.g. Scalar
        return stub
    return _stub_map[stub_type](stub)
