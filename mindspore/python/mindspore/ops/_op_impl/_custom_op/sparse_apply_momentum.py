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
"""
sparse_apply_momentum
"""
from impl.sparse_apply_common import SparseApply
import te.platform as tbe_platform
from te.utils import para_check
from te.utils.error_manager import error_manager_vector
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

sparse_apply_momentum_op_info = TBERegOp("SparseApplyMomentum") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("sparse_apply_momentum.so") \
    .compute_cost(10) \
    .kernel_name("sparse_apply_momentum") \
    .partial_flag(True) \
    .attr("use_locking", "optional", "bool", "true,false", "false") \
    .attr("use_nesterov", "optional", "bool", "true,false", "false") \
    .input(0, "var", False, "required", "all") \
    .input(1, "accum", False, "required", "all") \
    .input(2, "lr", False, "required", "all") \
    .input(3, "momentum", False, "required", "all") \
    .input(4, "grad", False, "required", "all") \
    .input(5, "indices", False, "required", "all") \
    .output(0, "var", False, "required", "all") \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.I32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.I64_Default, DataType.F32_Default) \
    .get_op_info()

@op_info_register(sparse_apply_momentum_op_info)
def _sparse_apply_momentum_tbe():
    """SparseApplyMomentum TBE register"""
    return


class SparseApplyMomentum(SparseApply):
    """
    Function: use to store sparse_apply_momentum base parameters
    """

    # pylint: disable=invalid-name,too-many-arguments
    def __init__(self, var, accum, lr, momentum, grad, indices, use_locking, use_nesterov, kernel_name):
        """
        Init sparse_apply_momentum base parameters
        """
        super(SparseApplyMomentum, self).__init__(var, grad, indices, kernel_name)
        self.accum_shape = accum.get("shape")
        self.accum_dtype = accum.get("dtype").lower()
        self.lr_shape = lr.get("shape")
        self.lr_dtype = lr.get("dtype").lower()
        self.momentum_shape = momentum.get("shape")
        self.momentum_dtype = momentum.get("dtype").lower()
        self.use_locking = use_locking
        self.use_nesterov = use_nesterov
        self.vdiv_support = False

        self.lr_scalar = self.tik_instance.Scalar(self.lr_dtype)
        self.momentum_scalar = self.tik_instance.Scalar(self.momentum_dtype)

        self._check_param()

    def _check_param(self):
        """
        Check parameter
        """
        add_support = tbe_platform.api_check_support("tik.vadd", "float32")
        self.vdiv_support = tbe_platform.api_check_support("tik.vdiv", "float32")

        para_check.check_shape(self.var_shape, param_name="var")
        para_check.check_shape(self.accum_shape, param_name="accum")
        para_check.check_shape(self.lr_shape, param_name="lr")
        para_check.check_shape(self.momentum_shape, param_name="momentum")
        para_check.check_shape(self.grad_shape, param_name="grad")
        para_check.check_shape(self.indices_shape, param_name="indices")

        para_check.check_dtype(self.var_dtype, ("float32",), param_name="var")
        para_check.check_dtype(self.accum_dtype, ("float32",), param_name="accum")
        para_check.check_dtype(self.lr_dtype, ("float32",), param_name="lr")
        para_check.check_dtype(self.momentum_dtype, ("float32",), param_name="momentum")
        para_check.check_dtype(self.grad_dtype, ("float32",), param_name="grad")
        para_check.check_dtype(self.indices_dtype, ("int32", "int64"), param_name="indices")

        if self.accum_shape != self.var_shape:
            error_manager_vector.raise_err_inputs_shape_not_equal("sparse_apply_momentum", "accum", "var",
                                                                  self.accum_shape, self.var_shape, self.var_shape)

    # pylint: disable=too-many-locals,too-many-statements
    def _calculate(self, repeat_times, mask, offset):
        """
        The logical
        """
        tmp_ub = self._get_ub("tmp_ub")[offset]
        tmp2_ub = self._get_ub("tmp2_ub")[offset]
        tmp3_ub = self._get_ub("tmp3_ub")[offset]

        lr_ub = self._get_ub("lr_ub")
        lr_gm = self._get_scalar_gm("lr_gm")
        self.tik_instance.tensor_mov(lr_ub, lr_gm, '', 1, 1, 0, 0)
        self.lr_scalar.set_as(lr_ub[0])

        momentum_ub = self._get_ub("momentum_ub")
        momentum_gm = self._get_scalar_gm("momentum_gm")
        self.tik_instance.tensor_mov(momentum_ub, momentum_gm, '', 1, 1, 0, 0)
        self.momentum_scalar.set_as(momentum_ub[0])

        if self.each_row_data_num <= self.cache_threshold_col:
            var_ub = self._get_ub("var_align_ub")[offset]
            accum_ub = self._get_ub("accum_align_ub")[offset]
            grad_ub = self.grad_align_ub[offset]
        else:
            var_ub = self._get_ub("var_ub")[offset]
            accum_ub = self._get_ub("accum_ub")[offset]
            grad_ub = self.grad_ub[offset]

        # accum = accum * momentum + grad
        self.tik_instance.vmuls(mask, accum_ub, accum_ub, self.momentum_scalar, repeat_times, 1, 1, 8, 8)
        self.tik_instance.vadd(mask, accum_ub, accum_ub, grad_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        if self.use_nesterov:
            # var -=grad*lr+ lr * momentum * accum.
            self.tik_instance.vmuls(mask, tmp2_ub, grad_ub, self.lr_scalar, repeat_times, 1, 1, 8, 8)
            self.tik_instance.vmuls(mask, tmp3_ub, accum_ub, self.momentum_scalar, repeat_times, 1, 1, 8, 8)
            self.tik_instance.vmuls(mask, tmp3_ub, tmp3_ub, self.lr_scalar, repeat_times, 1, 1, 8, 8)
            self.tik_instance.vadd(mask, tmp_ub, tmp2_ub, tmp3_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            self.tik_instance.vsub(mask, var_ub, var_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        else:
            self.tik_instance.vmuls(mask, tmp_ub, accum_ub, self.lr_scalar, repeat_times, 1, 1, 8, 8)
            self.tik_instance.vsub(mask, var_ub, var_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)


# pylint: disable=too-many-arguments,unused-argument,invalid-name
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_OUTPUT,
                            para_check.OPTION_ATTR_BOOL, para_check.OPTION_ATTR_BOOL, para_check.KERNEL_NAME)
def sparse_apply_momentum(var,
                          accum,
                          lr,
                          momentum,
                          grad,
                          indices,
                          out,
                          use_locking=False,
                          use_nesterov=False,
                          kernel_name="sparse_apply_momentum"):
    """
    :param var: dict
        data of input var
        datatype supports float32,float16
    :param accum: dict
        data of input var
        datatype supports float32,float16
    :param lr: const
        data of lr
        datatype supports float32,float16,int32
    :param momentum: const
        data of momentum
        datatype supports float32,float16,int32
    :param grad: dict
        data of grad
        datatype supports float32,float16
    :param indices:dict
        data of indices
        datatype supports int32
    :param out: dict
    :param use_locking: bool
        not used in this compute
    :param use_nesterov: bool
    :param kernel_name: str
        kernel name, default value is "sparse_apply_momentum"
    :return:
    """
    apply_momentum = SparseApplyMomentum(var,
                                         accum,
                                         lr,
                                         momentum,
                                         grad,
                                         indices,
                                         use_locking,
                                         use_nesterov,
                                         kernel_name)
    var_shape = var.get("shape")
    var_dtype = var.get("dtype").lower()

    apply_momentum.add_input("var_in_gm", var_dtype, var_shape)
    apply_momentum.add_input("accum_in_gm", var_dtype, var_shape)
    apply_momentum.allocate_scalar_gm("lr_gm", var_dtype)
    apply_momentum.allocate_scalar_gm("momentum_gm", var_dtype)

    apply_momentum.add_output("out_gm", var_dtype, var_shape)

    apply_momentum.reserve_ub("var_ub", var_dtype, "var_align_ub")
    apply_momentum.reserve_ub("accum_ub", var_dtype, "accum_align_ub")
    apply_momentum.reserve_ub("lr_ub", var_dtype, is_scalar=True)
    apply_momentum.reserve_ub("momentum_ub", var_dtype, is_scalar=True)
    apply_momentum.reserve_ub("tmp_ub", var_dtype)
    apply_momentum.reserve_ub("tmp2_ub", var_dtype)
    apply_momentum.reserve_ub("tmp3_ub", var_dtype)

    apply_momentum.set_var_rows(var_shape[0])
    apply_momentum.sparse_apply_operator()
    