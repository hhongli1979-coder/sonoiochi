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
"""SparseApplyAdagradDA op"""
import math as mh
import te.platform as tbe_platform
from te.utils import para_check
from te.utils.error_manager import error_manager_vector
from impl.sparse_apply_common import SparseApply
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

sparse_apply_adagrad_da_op_info = TBERegOp("SparseApplyAdagradDA") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("sparse_apply_adagrad_da.so") \
    .compute_cost(10) \
    .kernel_name("sparse_apply_adagrad_da") \
    .partial_flag(True) \
    .attr("use_locking", "optional", "bool", "true,false", "false") \
    .input(0, "var", False, "required", "all") \
    .input(1, "grad_accum", False, "required", "all") \
    .input(2, "grad_square_accum", False, "required", "all") \
    .input(3, "lr", False, "required", "all") \
    .input(4, "l1", False, "required", "all") \
    .input(5, "l2", False, "required", "all") \
    .input(6, "global_step", False, "required", "all") \
    .input(7, "grad", False, "required", "all") \
    .input(8, "indices", False, "required", "all") \
    .output(0, "var", False, "required", "all") \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.I32_Default, DataType.F32_Default,
                  DataType.I32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.F32_Default, DataType.I32_Default, DataType.F32_Default,
                  DataType.I64_Default, DataType.F32_Default) \
    .get_op_info()


@op_info_register(sparse_apply_adagrad_da_op_info)
def _sparse_apply_adagrad_da_tbe():
    """SparseApplyAdagradDA TBE register"""
    return

# pylint: disable=too-many-instance-attributes
class SparseApplyAdagradDA(SparseApply):
    """
        Function: use to store sparse_apply_dagrad_da base parameters
    """

    # pylint: disable=too-many-statements,too-many-arguments
    def __init__(self, var, grad_accum, grad_square_accum, lr, l1, l2, global_step, grad, indices, kernel_name):
        """
        Init sparse_apply_dagrad_da base parameters

        Parameters
        ----------
        var: dict
            dict of tensor var, include shape and dtype.
        grad_accum: dict
            dict of tensor grad_accum, include shape and dtype.
        grad_square_accum: dict
            dict of tensor grad_square_accum, include shape and dtype.
            Must have the same dtype and shape as var.
        lr: dict
            dict of scalar learning_rate,
            Must have the same dtype as var.
        l1: dict
            scalar
            Must have the same dtype as lr
        l2: dict
            scalar
            Must have the same dtype as lr
        global_step: dict
            scalar
            Must have the same dtype as int32
        grad: dict
            dict of tensor grad,
            Must have the same dtype as var.
        indices: dict
           dict of tensor indices, include shape and dtype, only support int32.
        kernel_name: str
            default value is "sparse_apply_dagrad_da"

        Returns:
        None
        """
        super(SparseApplyAdagradDA, self).__init__(var, grad, indices, kernel_name)

        self.var_shape = var.get("shape")
        self.var_dtype = var.get("dtype").lower()

        self.grad_accum_shape = grad_accum.get("shape")
        self.grad_accum_dtype = grad_accum.get("dtype").lower()

        self.grad_square_accum_shape = grad_square_accum.get("shape")
        self.grad_square_accum_dtype = grad_square_accum.get("dtype").lower()

        self.lr_shape = lr.get("shape")
        self.lr_dtype = lr.get("dtype").lower()

        self.l1_shape = l1.get("shape")
        self.l1_dtype = l1.get("dtype").lower()

        self.l2_shape = l2.get("shape")
        self.l2_dtype = l2.get("dtype").lower()

        self.global_step_shape = global_step.get("shape")
        self.global_step_dtype = global_step.get("dtype").lower()

        self.vdiv_support = False

        self.var_ub_shape = None
        self.cols_per_part = None
        self.indices_ub_shape = None
        self.cols_per_core = None
        self.num_multi_rows = None
        self.block_num = None
        self.partial_factor = None
        self.indices_ub_number = None
        self.indices_step = None
        self.cache_threshold_col = None
        self.num_indices_per_batch = None
        self.cols_last_core = None

        self.lr_scalar = self.tik_instance.Scalar(self.lr_dtype)
        self.l1_scalar = self.tik_instance.Scalar(self.l1_dtype)
        self.l2_scalar = self.tik_instance.Scalar(self.l2_dtype)
        self.global_step_scalar = self.tik_instance.Scalar(self.global_step_dtype)

        self.global_scalar = self.tik_instance.Scalar(dtype="float32")

        self._check_param()

    def _calc_tilling_param(self):
        """
        calculate tiling parameters

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # +1 for grad
        ub_block_num = len(self.ub_reserved) + 1

        indices_size_bytes = self.ub_size_bytes // 100
        indices_cnt = indices_size_bytes // self.indices_dtype_bytes_size

        if self.indices_num <= indices_cnt:
            indices_cnt = self.indices_num

        remain_ub_mem = self.ub_size_bytes - indices_cnt * self.indices_dtype_bytes_size
        update_num_per_ub = remain_ub_mem // self.grad_dtype_bytes_size // ub_block_num
        update_num_per_ub = mh.ceil(update_num_per_ub / self.grad_each_block) * self.grad_each_block

        self.var_ub_shape = (update_num_per_ub,)
        self.indices_ub_shape = (indices_cnt,)
        self.cols_per_part = update_num_per_ub
        self.num_indices_per_batch = indices_cnt
        self.cache_threshold_col = self.block_len - 1

        self.num_multi_rows = 32  # must be 32 factor for align
        if self.var_rows < self.num_multi_rows:
            self.num_multi_rows = self.var_rows
        elif self.var_rows > self.num_multi_rows:
            self.num_multi_rows = self.var_rows

        core_num = tbe_platform.get_soc_spec(tbe_platform.CORE_NUM)
        self.block_num = core_num
        if self.num_indices < core_num and self.each_row_data_num > self.cache_threshold_col:
            self.block_num = self.num_indices
            # 1024 = 32*32
            if self.block_num * 2 <= core_num and self.each_row_data_num >= 1024:
                self.partial_factor = core_num // self.block_num
                self.block_num = self.block_num * self.partial_factor
                self.cols_per_core = self.each_row_data_num // self.partial_factor
                self.cols_last_core = self.each_row_data_num - self.cols_per_core * (self.partial_factor - 1)

        if self.each_row_data_num <= self.cache_threshold_col:
            self.block_num = self.var_rows // self.num_multi_rows
            if self.block_num > core_num:
                self.block_num = core_num
            if self.block_num <= 0:
                self.block_num = 1

        self.indices_step = self.var_rows // self.block_num
        self.indices_ub_number = indices_cnt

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
            error_manager_vector.raise_err_input_dtype_not_supported("sparse_apply_adagrad_da", "var", [],
                                                                     self.var_dtype)

        para_check.check_shape(self.var_shape, param_name="var")
        para_check.check_shape(self.grad_accum_shape, param_name="grad_accum")
        para_check.check_shape(self.grad_square_accum_shape, param_name="grad_square_accum")

        para_check.check_shape(self.grad_shape, param_name="grad")
        para_check.check_shape(self.indices_shape, param_name="indices")

        para_check.check_shape(self.lr_shape, param_name="lr")
        para_check.check_shape(self.l1_shape, param_name="l1")
        para_check.check_shape(self.l2_shape, param_name="l2")
        para_check.check_shape(self.global_step_shape, param_name="global_step")

        para_check.check_dtype(self.var_dtype, ("float32",), param_name="var")
        para_check.check_dtype(self.grad_accum_dtype, ("float32",), param_name="grad_accum")
        para_check.check_dtype(self.grad_square_accum_dtype, ("float32",), param_name="grad_square_accum")
        para_check.check_dtype(self.grad_dtype, ("float32",), param_name="grad")
        para_check.check_dtype(self.indices_dtype, ("int32", "int64"), param_name="indices")
        para_check.check_dtype(self.lr_dtype, ("float32",), param_name="lr")
        para_check.check_dtype(self.l1_dtype, ("float32",), param_name="l1")
        para_check.check_dtype(self.l2_dtype, ("float32",), param_name="l2")
        para_check.check_dtype(self.global_step_dtype, ("int32",), param_name="global_step")

        if self.grad_accum_shape != self.var_shape:
            error_manager_vector.raise_err_inputs_shape_not_equal("sparse_apply_adagrad_da", "grad_accum", "var",
                                                                  self.grad_accum_shape,
                                                                  self.var_shape, self.var_shape)

        if self.grad_square_accum_shape != self.var_shape:
            error_manager_vector.raise_err_inputs_shape_not_equal("sparse_apply_adagrad_da", "grad_square_accum", "var",
                                                                  self.grad_square_accum_shape,
                                                                  self.var_shape, self.var_shape)

    def _calculate(self, repeat_times, mask, offset):
        """SparseApplyAdagradDA compute"""
        tmp_ub = self._get_ub("tmp_ub")[offset]
        lr1_ub = self._get_ub("lr1_ub")[offset]
        lr2_ub = self._get_ub("lr2_ub")[offset]
        grad_accum_abs_ub = self._get_ub("grad_accum_abs_ub")[offset]

        lr_ub = self._get_ub("lr_ub")
        lr_gm = self._get_scalar_gm("lr_gm")

        l1_ub = self._get_ub("l1_ub")
        l1_gm = self._get_scalar_gm("l1_gm")

        l2_ub = self._get_ub("l2_ub")
        l2_gm = self._get_scalar_gm("l2_gm")

        global_step_ub = self._get_ub("global_step_ub")
        global_step_gm = self._get_scalar_gm("global_step_gm")

        self.tik_instance.data_move(lr_ub, lr_gm, 0, 1, 1, 0, 0)
        self.lr_scalar.set_as(lr_ub[0])
        self.tik_instance.data_move(l1_ub, l1_gm, 0, 1, 1, 0, 0)
        self.l1_scalar.set_as(l1_ub[0])
        self.tik_instance.data_move(l2_ub, l2_gm, 0, 1, 1, 0, 0)
        self.l2_scalar.set_as(l2_ub[0])
        self.tik_instance.data_move(global_step_ub, global_step_gm, 0, 1, 1, 0, 0)
        self.global_step_scalar.set_as(global_step_ub[0])

        if self.each_row_data_num <= self.cache_threshold_col:
            var_ub = self._get_ub("var_align_ub")[offset]
            grad_accum_ub = self._get_ub("grad_accum_align_ub")[offset]
            grad_square_accum_ub = self._get_ub("grad_square_accum_align_ub")[offset]
            grad_ub = self.grad_align_ub[offset]
        else:
            var_ub = self._get_ub("var_ub")[offset]
            grad_accum_ub = self._get_ub("grad_accum_ub")[offset]
            grad_square_accum_ub = self._get_ub("grad_square_accum_ub")[offset]
            grad_ub = self.grad_ub[offset]

        # int32 to float32
        self.tik_instance.scalar_conv('', self.global_scalar, self.global_step_scalar)

        # Procedure1: grad_square_accum = grad_square_accum + grad * grad
        self.tik_instance.vmul(mask, tmp_ub, grad_ub, grad_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        self.tik_instance.vadd(mask, grad_square_accum_ub, grad_square_accum_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        # End Procedure1

        # Procedure2: grad_accum = grad_accum + grad
        self.tik_instance.vadd(mask, grad_accum_ub, grad_accum_ub, grad_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        # End Procedure2

        # Procedure3: lr1 =  sqrt(grad_square_accum)/(lr_scalar*global_step_scalar)
        # Step1: tmp = sqrt(grad_square_accum)
        self.tik_instance.vsqrt(mask, tmp_ub, grad_square_accum_ub, repeat_times, 1, 1, 8, 8)
        # Step2: lr1 = tmp /(lr_scalar*global_step_scalar)
        self.tik_instance.vmuls(mask, lr1_ub, tmp_ub, 1.0 / (self.global_scalar * self.lr_scalar),
                                repeat_times, 1, 1, 8, 8)
        # End Procedure3

        # Procedure4: lr2 = 1.0 / (l2 + lr1)
        # Step1: lr2 = lr1 + l2
        self.tik_instance.vadds(mask, lr2_ub, lr1_ub, self.l2_scalar, repeat_times, 1, 1, 8, 8)
        # Step3: lr2 = 1.0 / lr2
        self.tik_instance.vrec(mask, lr2_ub, lr2_ub, repeat_times, 1, 1, 8, 8)
        # End Procedure4

        with self.tik_instance.if_scope(self.l1_scalar > 0):
            # Procedure5: var = -1*np.sign(grad_accum) * np.maximum(np.abs(grad_accum)/global_step - l1, 0.0) * lr2
            # Step1: grad_accum_abs = abs(grad_accum)
            self.tik_instance.vabs(mask, grad_accum_abs_ub, grad_accum_ub, repeat_times, 1, 1, 8, 8)
            # Step2: grad_accum_abs = grad_accum_abs/global_step
            self.tik_instance.vmuls(mask, tmp_ub, grad_accum_abs_ub, 1.0 / self.global_scalar, repeat_times, 1, 1, 8, 8)
            # Step3: var = grad_accum_abs/global_step -l1
            self.tik_instance.vadds(mask, var_ub, tmp_ub, -1.0 * self.l1_scalar, repeat_times, 1, 1, 8, 8)
            # Step4: tmp = 0.0
            self.tik_instance.vmuls(mask, tmp_ub, var_ub, 0.0, repeat_times, 1, 1, 8, 8)
            # Step5: var = maximum(var, tmp)
            self.tik_instance.vmax(mask, var_ub, var_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step6: tmp = sign(grad_accum)
            #            = abs(grad_accum) / (grad_accum + 1.18e-38)
            # Step6-1: tmp = grad_accum + 1.18e-38
            self.tik_instance.vadds(mask, tmp_ub, grad_accum_ub, 1.18e-38, repeat_times, 1, 1, 8, 8)
            # Step6-2: tmp = grad_accum_abs / tmp
            self.tik_instance.vrec(mask, tmp_ub, tmp_ub, repeat_times, 1, 1, 8, 8)
            self.tik_instance.vabs(mask, grad_accum_abs_ub, grad_accum_ub, repeat_times, 1, 1, 8, 8)
            self.tik_instance.vmul(mask, tmp_ub, grad_accum_abs_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step7: var = tmp * var
            self.tik_instance.vmul(mask, var_ub, var_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step10: var = var * lr2
            self.tik_instance.vmul(mask, var_ub, var_ub, lr2_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step10: var = var *-1
            self.tik_instance.vmuls(mask, var_ub, var_ub, -1.0, repeat_times, 1, 1, 8, 8)
        # End Procedure5
        with self.tik_instance.else_scope():
            # Procedure6: var = -1*(grad_accum/global_step)* lr2
            # Step1:tmp = -1*grad_accum/global_step
            self.tik_instance.vmuls(mask, tmp_ub, grad_accum_ub, -1.0 / self.global_scalar, repeat_times, 1, 1, 8, 8)
            # Step2:var = tmp*lr2
            self.tik_instance.vmul(mask, var_ub, tmp_ub, lr2_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        # End Procedure6


# pylint: disable=too-many-arguments,unused-argument,invalid-name,too-many-locals
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_OUTPUT,
                            para_check.OPTION_ATTR_BOOL, para_check.KERNEL_NAME)
def sparse_apply_adagrad_da(var,
                            grad_accum,
                            grad_square_accum,
                            lr,
                            l1,
                            l2,
                            global_step,
                            grad,
                            indices,
                            var_out,
                            use_locking=False,
                            kernel_name="sparse_apply_adagrad_da"):
    """
    Adds sparse updates to the variable referenced by resource.

    Parameters
    ----------
    var: dict
        dict of tensor var, include shape and dtype,
        dtype only support float32.
    grad_accum: dict
        dict of tensor grad_accum, include shape and dtype.
        Must have the same dtype and shape as var.
    grad_square_accum: dict
        dict of tensor grad_square_accum, include shape and dtype.
        Must have the same dtype and shape as var.
    lr: dict
        dict of scalar lr,
        Must have the same dtype as var.
    l1: dict
        scalar
        Must have the same dtype as lr.
    l2: dict
        scalar
        Must have the same dtype as lr.
    global_step: dict
        scalar
        Must have the same dtype as int32.
    grad: dict
        dict of tensor grad,
        Must have the same dtype  as var.
    indices: dict
       dict of tensor indices, include shape and dtype, only support int32.
    var_out: dict
        dict of out_var, include shape and dtype.
    use_locking: bool
        not used in this compute
    kernel_name: str
        kernel name, default value is "sparse_apply_adagrad_da"

    Returns:
    None
    """
    sparse_apply_ada = SparseApplyAdagradDA(var, grad_accum, grad_square_accum, lr, l1, l2, global_step, grad,
                                            indices, kernel_name)

    var_shape = var.get("shape")
    var_dtype = var.get("dtype").lower()

    sparse_apply_ada.add_input("var_in_gm", var_dtype, var_shape)
    sparse_apply_ada.add_input("grad_accum_in_gm", var_dtype, var_shape)
    sparse_apply_ada.add_input("grad_square_in_gm", var_dtype, var_shape)

    sparse_apply_ada.allocate_scalar_gm("lr_gm", var_dtype)
    sparse_apply_ada.allocate_scalar_gm("l1_gm", var_dtype)
    sparse_apply_ada.allocate_scalar_gm("l2_gm", var_dtype)
    sparse_apply_ada.allocate_scalar_gm("global_step_gm", "int32")

    sparse_apply_ada.add_output("var_out_gm", var_dtype, var_shape)

    sparse_apply_ada.reserve_ub("var_ub", var_dtype, "var_align_ub")
    sparse_apply_ada.reserve_ub("grad_accum_ub", var_dtype, "grad_accum_align_ub")
    sparse_apply_ada.reserve_ub("grad_square_accum_ub", var_dtype, "grad_square_accum_align_ub")

    sparse_apply_ada.reserve_ub("lr_ub", var_dtype, is_scalar=True)
    sparse_apply_ada.reserve_ub("l1_ub", var_dtype, is_scalar=True)
    sparse_apply_ada.reserve_ub("l2_ub", var_dtype, is_scalar=True)
    sparse_apply_ada.reserve_ub("global_step_ub", "int32", is_scalar=True)

    sparse_apply_ada.reserve_ub("tmp_ub", var_dtype)
    sparse_apply_ada.reserve_ub("lr1_ub", var_dtype)
    sparse_apply_ada.reserve_ub("lr2_ub", var_dtype)
    sparse_apply_ada.reserve_ub("grad_accum_abs_ub", var_dtype)

    sparse_apply_ada.set_var_rows(var_shape[0])
    sparse_apply_ada.sparse_apply_operator()
