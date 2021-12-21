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
sparse_apply_centered_rms_prop
"""
import te.platform as tbe_platform
from impl.sparse_apply_common import SparseApply
from te.utils.para_check import para_check
from te.utils.error_manager import error_manager_vector
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

sparse_apply_centered_rms_prop_op_info = TBERegOp("SparseApplyCenteredRMSProp") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("sparse_apply_centered_rms_prop.so") \
    .compute_cost(10) \
    .kernel_name("sparse_apply_centered_rms_prop") \
    .partial_flag(True) \
    .attr("use_locking", "optional", "bool", "true,false", "false") \
    .input(0, "var", False, "required", "all") \
    .input(1, "mg", False, "required", "all") \
    .input(2, "ms", False, "required", "all") \
    .input(3, "mom", False, "required", "all") \
    .input(4, "lr", False, "required", "all") \
    .input(5, "rho", False, "required", "all") \
    .input(6, "momentum", False, "required", "all") \
    .input(7, "epsilon", False, "required", "all") \
    .input(8, "grad", False, "required", "all") \
    .input(9, "indices", False, "required", "all") \
    .output(0, "var", False, "required", "all") \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.I32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.I64_Default, DataType.F32_Default) \
    .get_op_info()

@op_info_register(sparse_apply_centered_rms_prop_op_info)
def _sparse_apply_centered_rms_prop_tbe():
    """SparseApplyCenteredRMSProp TBE register"""
    return


# pylint: disable=too-many-instance-attributes
class SparseApplyCenteredRMSProp(SparseApply):
    """
        Function: use to store sparse_apply_centered_rms_prop base parameters
    """

    # pylint: disable=too-many-statements,too-many-arguments
    def __init__(self, var, mg, ms, mom, lr, rho, momentum, epsilon, grad, indices, kernel_name):
        """
        Init sparse_apply_centered_rms_prop base parameters

        Parameters
        ----------
        var: dict
            dict of tensor var, include shape and dtype.
        mg: dict
            dict of tensor mg, include shape and dtype.
        ms: dict
            dict of tensor ms, include shape and dtype.
            Must have the same dtype and shape as var.
        mom: dict
            dict of tensor mom, include shape and dtype.
            Must have the same dtype and shape as var.
        lr: dict
            dict of scalar learning_rate,
            Must have the same dtype as var.
        rho: dict
            scalar
        momentum: dict
            scalar
        epsilon: dict
            scalar
        grad: dict
            dict of tensor grad,
            Must have the same dtype as var.
        indices: dict
           dict of tensor indices, include shape and dtype, only support int32.
        kernel_name: str
            default value is "sparse_apply_centered_rms_prop"

        Returns:
        None
        """
        super(SparseApplyCenteredRMSProp, self).__init__(var, grad, indices, kernel_name)

        self.var_shape = var.get("shape")
        self.var_dtype = var.get("dtype").lower()

        self.mg_shape = mg.get("shape")
        self.mg_dtype = mg.get("dtype").lower()

        self.ms_shape = ms.get("shape")
        self.ms_dtype = ms.get("dtype").lower()

        self.mom_shape = mom.get("shape")
        self.mom_dtype = mom.get("dtype").lower()

        self.lr_shape = lr.get("shape")
        self.lr_dtype = lr.get("dtype").lower()

        self.rho_shape = rho.get("shape")
        self.rho_dtype = rho.get("dtype").lower()

        self.momentum_shape = momentum.get("shape")
        self.momentum_dtype = momentum.get("dtype").lower()

        self.epsilon_shape = epsilon.get("shape")
        self.epsilon_dtype = epsilon.get("dtype").lower()

        self.vdiv_support = False

        self.lr_scalar = self.tik_instance.Scalar(self.lr_dtype)
        self.rho_scalar = self.tik_instance.Scalar(self.rho_dtype)
        self.momentum_scalar = self.tik_instance.Scalar(self.momentum_dtype)
        self.epsilon_scalar = self.tik_instance.Scalar(self.epsilon_dtype)

        self._check_param()

    def _check_param(self):
        """
        Check parameter

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        add_support = tbe_platform.api_check_support("tik.vadd", "float32")

        self.vdiv_support = tbe_platform.api_check_support("tik.vdiv", "float32")

        if self.var_dtype == "float32" and not add_support:
            error_manager_vector.raise_err_input_dtype_not_supported("sparse_apply_centered_rms_prop", "var", [],
                                                                     self.var_dtype)

        para_check.check_shape(self.var_shape, param_name="var")
        para_check.check_shape(self.mg_shape, param_name="mg")
        para_check.check_shape(self.ms_shape, param_name="ms")
        para_check.check_shape(self.mom_shape, param_name="mom")
        para_check.check_shape(self.lr_shape, param_name="lr")
        para_check.check_shape(self.rho_shape, param_name="rho")
        para_check.check_shape(self.momentum_shape, param_name="momentum")
        para_check.check_shape(self.epsilon_shape, param_name="epsilon")
        para_check.check_dtype(self.var_dtype, ("float32",), param_name="var")
        para_check.check_dtype(self.var_dtype, ("float32",), param_name="mg")
        para_check.check_dtype(self.ms_dtype, ("float32",), param_name="ms")
        para_check.check_dtype(self.mom_dtype, ("float32",), param_name="mom")
        para_check.check_dtype(self.lr_dtype, ("float32",), param_name="lr")
        para_check.check_dtype(self.rho_dtype, ("float32",), param_name="rho")
        para_check.check_dtype(self.momentum_dtype, ("float32",), param_name="momentum")
        para_check.check_dtype(self.epsilon_dtype, ("float32",), param_name="epsilon")

        if self.mg_shape != self.var_shape:
            error_manager_vector.raise_err_inputs_shape_not_equal("sparse_apply_centered_rms_prop", "mg", "var",
                                                                  self.mg_shape, self.var_shape, self.var_shape)

        if self.ms_shape != self.var_shape:
            error_manager_vector.raise_err_inputs_shape_not_equal("sparse_apply_centered_rms_prop", "ms", "var",
                                                                  self.ms_shape, self.var_shape, self.var_shape)

        if self.mom_shape != self.var_shape:
            error_manager_vector.raise_err_inputs_shape_not_equal("sparse_apply_centered_rms_prop", "mom", "var",
                                                                  self.mom_shape, self.var_shape, self.var_shape)

    def _calculate(self, repeat_times, mask, offset):
        """ calculate """
        tmp_ub = self._get_ub("tmp_ub")[offset]

        lr_ub = self._get_ub("lr_ub")
        lr_gm = self._get_scalar_gm("lr_gm")
        rho_ub = self._get_ub("rho_ub")
        rho_gm = self._get_scalar_gm("rho_gm")
        momentum_ub = self._get_ub("momentum_ub")
        momentum_gm = self._get_scalar_gm("momentum_gm")
        epsilon_ub = self._get_ub("epsilon_ub")
        epsilon_gm = self._get_scalar_gm("epsilon_gm")

        self.tik_instance.tensor_mov(lr_ub, lr_gm, '', 1, 1, 0, 0)
        self.lr_scalar.set_as(lr_ub[0])
        self.tik_instance.tensor_mov(rho_ub, rho_gm, '', 1, 1, 0, 0)
        self.rho_scalar.set_as(rho_ub[0])
        self.tik_instance.tensor_mov(momentum_ub, momentum_gm, '', 1, 1, 0, 0)
        self.momentum_scalar.set_as(momentum_ub[0])
        self.tik_instance.tensor_mov(epsilon_ub, epsilon_gm, '', 1, 1, 0, 0)
        self.epsilon_scalar.set_as(epsilon_ub[0])

        if self.each_row_data_num <= self.cache_threshold_col:
            var_ub = self._get_ub("var_align_ub")[offset]
            mg_ub = self._get_ub("mg_align_ub")[offset]
            ms_ub = self._get_ub("ms_align_ub")[offset]
            mom_ub = self._get_ub("mom_align_ub")[offset]
            grad_ub = self.grad_align_ub[offset]
        else:
            var_ub = self._get_ub("var_ub")[offset]
            mg_ub = self._get_ub("mg_ub")[offset]
            ms_ub = self._get_ub("ms_ub")[offset]
            mom_ub = self._get_ub("mom_ub")[offset]
            grad_ub = self.grad_ub[offset]

        # ms_ = ms * rho + grad * grad * (1 - rho)
        self.tik_instance.vmuls(mask, ms_ub, ms_ub, self.rho_scalar, repeat_times, 1, 1, 8, 8)
        self.tik_instance.vmul(mask, tmp_ub, grad_ub, grad_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        self.tik_instance.vmuls(mask, tmp_ub, tmp_ub, (1 - self.rho_scalar), repeat_times, 1, 1, 8, 8)
        self.tik_instance.vadd(mask, ms_ub, ms_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)

        # mg_ = mg * rho + grad * (1 - rho)
        self.tik_instance.vmuls(mask, mg_ub, mg_ub, self.rho_scalar, repeat_times, 1, 1, 8, 8)
        self.tik_instance.vmuls(mask, tmp_ub, grad_ub, (1 - self.rho_scalar), repeat_times, 1, 1, 8, 8)
        self.tik_instance.vadd(mask, mg_ub, mg_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)

        # mom_ = mom * momentum + (ms_ - mg * mg + epsilon).rsqrt() * lr * grad
        self.tik_instance.vmuls(mask, mom_ub, mom_ub, self.momentum_scalar, repeat_times, 1, 1, 8, 8)
        self.tik_instance.vmul(mask, tmp_ub, mg_ub, mg_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        self.tik_instance.vsub(mask, tmp_ub, ms_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        self.tik_instance.vadds(mask, tmp_ub, tmp_ub, self.epsilon_scalar, repeat_times, 1, 1, 8, 8)
        self.tik_instance.vsqrt(mask, tmp_ub, tmp_ub, repeat_times, 1, 1, 8, 8)
        self.tik_instance.vmuls(mask, grad_ub, grad_ub, self.lr_scalar, repeat_times, 1, 1, 8, 8)

        if self.vdiv_support:
            self.tik_instance.vdiv(mask, tmp_ub, grad_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        else:
            self.tik_instance.vrec(mask, tmp_ub, tmp_ub, repeat_times, 1, 1, 8, 8)
            self.tik_instance.vmul(mask, tmp_ub, grad_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        self.tik_instance.vadd(mask, mom_ub, mom_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)

        # var_ = var - mom_
        self.tik_instance.vsub(mask, var_ub, var_ub, mom_ub, repeat_times, 1, 1, 1, 8, 8, 8)


# pylint: disable=too-many-arguments,unused-argument,invalid-name,too-many-locals
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_OUTPUT,
                            para_check.OPTION_ATTR_BOOL, para_check.KERNEL_NAME)
def sparse_apply_centered_rms_prop(var,
                                   mg,
                                   ms,
                                   mom,
                                   lr,
                                   rho,
                                   momentum,
                                   epsilon,
                                   grad,
                                   indices,
                                   out_var,
                                   use_locking=False,
                                   kernel_name="sparse_apply_centered_rms_prop"):
    """
    Adds sparse updates to the variable referenced by resource.

    Parameters
    ----------
    var: dict
        dict of tensor var, include shape and dtype,
        dtype only support float32.
    mg: dict
        dict of tensor ms, include shape and dtype.
        Must have the same dtype and shape as var.
    ms: dict
        dict of tensor ms, include shape and dtype.
        Must have the same dtype and shape as var.
    mom: dict
        dict of tensor mom, include shape and dtype.
        Must have the same dtype and shape as var.
    lr: dict
        dict of scalar lr,
        Must have the same dtype as var.
    grad: dict
        dict of tensor grad,
        Must have the same dtype  as var.
    indices: dict
       dict of tensor indices, include shape and dtype, only support int32.
    out_var: dict
        dict of out_var, include shape and dtype.
    rho: dict
        scalar
    momentum: dict
        scalar
    epsilon: dict
        scalar
    use_locking: bool
        not used in this compute
    kernel_name: str
        kernel name, default value is "sparse_centered_apply_centered_rms_prop"

    Returns:
    None
    """
    apply_centered_rms_prop = SparseApplyCenteredRMSProp(var, mg, ms, mom, lr, rho, momentum, epsilon, grad,
                                                         indices, kernel_name)

    var_shape = var.get("shape")
    var_dtype = var.get("dtype").lower()

    apply_centered_rms_prop.add_input("var_in_gm", var_dtype, var_shape)
    apply_centered_rms_prop.add_input("mg_in_gm", var_dtype, var_shape)
    apply_centered_rms_prop.add_input("ms_in_gm", var_dtype, var_shape)
    apply_centered_rms_prop.add_input("mom_in_gm", var_dtype, var_shape)
    apply_centered_rms_prop.allocate_scalar_gm("lr_gm", var_dtype)
    apply_centered_rms_prop.allocate_scalar_gm("rho_gm", var_dtype)
    apply_centered_rms_prop.allocate_scalar_gm("momentum_gm", var_dtype)
    apply_centered_rms_prop.allocate_scalar_gm("epsilon_gm", var_dtype)

    apply_centered_rms_prop.add_output("var_out_gm", var_dtype, var_shape)
    apply_centered_rms_prop.reserve_ub("var_ub", var_dtype, "var_align_ub")
    apply_centered_rms_prop.reserve_ub("mg_ub", var_dtype, "mg_align_ub")
    apply_centered_rms_prop.reserve_ub("ms_ub", var_dtype, "ms_align_ub")
    apply_centered_rms_prop.reserve_ub("mom_ub", var_dtype, "mom_align_ub")
    apply_centered_rms_prop.reserve_ub("lr_ub", var_dtype, is_scalar=True)
    apply_centered_rms_prop.reserve_ub("rho_ub", var_dtype, is_scalar=True)
    apply_centered_rms_prop.reserve_ub("momentum_ub", var_dtype, is_scalar=True)
    apply_centered_rms_prop.reserve_ub("epsilon_ub", var_dtype, is_scalar=True)
    apply_centered_rms_prop.reserve_ub("tmp_ub", var_dtype)
    apply_centered_rms_prop.set_var_rows(var_shape[0])
    apply_centered_rms_prop.sparse_apply_operator()
