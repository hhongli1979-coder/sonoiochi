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
sparse_apply_proximal_gradient_descent.py
"""
from impl.sparse_apply_common import SparseApply
import te.platform as tbe_platform
from te.utils import para_check
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

sparse_apply_proximal_gradient_descent_op_info = TBERegOp("SparseApplyProximalGradientDescent") \
    .fusion_type("OPAQUE") \
    .async_flag(False) \
    .binfile_name("sparse_apply_proximal_gradient_descent.so") \
    .compute_cost(10) \
    .kernel_name("sparse_apply_proximal_gradient_descent") \
    .partial_flag(True) \
    .attr("use_locking", "optional", "bool", "true,false", "false") \
    .input(0, "var", False, "required", "all") \
    .input(1, "alpha", False, "required", "all") \
    .input(2, "l1", False, "required", "all") \
    .input(3, "l2", False, "required", "all") \
    .input(4, "grad", False, "required", "all") \
    .input(5, "indices", False, "required", "all") \
    .output(0, "var", False, "required", "all") \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.I32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default, DataType.I64_Default, DataType.F32_Default) \
    .get_op_info()

@op_info_register(sparse_apply_proximal_gradient_descent_op_info)
def _sparse_apply_proximal_gradient_descent_tbe():
    """SparseApplyProximalGradientDescent TBE register"""
    return


# pylint: disable=too-many-instance-attributes
class SparseApplyProximalGradientDescent(SparseApply):
    """
    Function: use to store sparse_apply_proximal_gradient_descent base parameters
    """

    # pylint: disable=invalid-name,too-many-arguments
    def __init__(self, var, alpha, l1, l2, grad, indices, kernel_name):
        """
        Init sparse_apply_proximal_gradient_descent base parameters
        """
        super().__init__(var, grad, indices, kernel_name)
        self.alpha_shape = alpha.get("shape")
        self.alpha_dtype = alpha.get("dtype").lower()
        self.l1_shape = l1.get("shape")
        self.l1_dtype = l1.get("dtype").lower()
        self.l2_shape = l2.get("shape")
        self.l2_dtype = l2.get("dtype").lower()
        self.vdiv_support = False

        self.alpha_scalar = self.tik_instance.Scalar(self.alpha_dtype)
        self.l1_scalar = self.tik_instance.Scalar(self.l1_dtype)
        self.l2_scalar = self.tik_instance.Scalar(self.l2_dtype)

        self._check_param()

    def _check_param(self):
        """
        Check parameter
        """
        add_support = tbe_platform.api_check_support("tik.vadd", "float32")
        self.vdiv_support = tbe_platform.api_check_support("tik.vdiv", "float32")

        para_check.check_shape(self.var_shape, param_name="var")
        para_check.check_shape(self.alpha_shape, param_name="alpha")
        para_check.check_shape(self.l1_shape, param_name="l1")
        para_check.check_shape(self.l2_shape, param_name="l2")
        para_check.check_shape(self.grad_shape, param_name="grad")
        para_check.check_shape(self.indices_shape, param_name="indices")

        para_check.check_dtype(self.var_dtype, ("float32",), param_name="var")
        para_check.check_dtype(self.alpha_dtype, ("float32",), param_name="alpha")
        para_check.check_dtype(self.l1_dtype, ("float32",), param_name="l1")
        para_check.check_dtype(self.l2_dtype, ("float32",), param_name="l2")
        para_check.check_dtype(self.grad_dtype, ("float32",), param_name="grad")
        para_check.check_dtype(self.indices_dtype, ("int32", "int64"), param_name="indices")


    # pylint: disable=too-many-locals,too-many-statements
    def _calculate(self, repeat_times, mask, offset):
        """
        The logical
        """
        tmp_ub = self._get_ub("tmp_ub")[offset]
        lr2_ub = self._get_ub("lr2_ub")[offset]
        prox_var_ub = self._get_ub("prox_var_ub")[offset]
        oct_float_ub = self._get_ub("oct_float_ub")  # eight float32

        alpha_ub = self._get_ub("alpha_ub")
        alpha_gm = self._get_scalar_gm("alpha_gm")
        self.tik_instance.tensor_mov(alpha_ub, alpha_gm, '', 1, 1, 0, 0)
        self.alpha_scalar.set_as(alpha_ub[0])
        l1_ub = self._get_ub("l1_ub")
        l1_gm = self._get_scalar_gm("l1_gm")
        self.tik_instance.tensor_mov(l1_ub, l1_gm, '', 1, 1, 0, 0)
        self.l1_scalar.set_as(l1_ub[0])
        l2_ub = self._get_ub("l2_ub")
        l2_gm = self._get_scalar_gm("l2_gm")
        self.tik_instance.tensor_mov(l2_ub, l2_gm, '', 1, 1, 0, 0)
        self.l2_scalar.set_as(l2_ub[0])

        if self.each_row_data_num <= self.cache_threshold_col:
            var_ub = self._get_ub("var_align_ub")[offset]
            grad_ub = self.grad_align_ub[offset]
        else:
            var_ub = self._get_ub("var_ub")[offset]
            grad_ub = self.grad_ub[offset]


        # Procedure1: lr2 = 1.0 / (1.0 + l2 * alpha)
        # Step1: lr2 = alpha * l2
        self.tik_instance.vmuls(mask, lr2_ub, alpha_ub, self.l2_scalar, repeat_times, 1, 1, 8, 8)
        # Step2: lr2 = lr2 + 1.0
        self.tik_instance.vadds(mask, lr2_ub, lr2_ub, 1.0, repeat_times, 1, 1, 8, 8)
        # Step3: lr2 = 1.0 / lr2
        if self.vdiv_support:
            self.tik_instance.vector_dup(8, oct_float_ub, 1, 1, 1, 8)
            self.tik_instance.vdiv(mask, lr2_ub, oct_float_ub, lr2_ub, repeat_times, 1, 0, 1, 8, 0, 8)
        else:
            self.tik_instance.vrec(mask, lr2_ub, lr2_ub, repeat_times, 1, 1, 8, 8)
        # End Procedure1

        # Procedure2: prox_var = var - grad * alpha
        # Step1: prox_var = grad * alpha
        self.tik_instance.vmul(mask, prox_var_ub, grad_ub, alpha_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        # Step2: prox_var = var - prox_var
        self.tik_instance.vsub(mask, prox_var_ub, var_ub, prox_var_ub, repeat_times, 1, 1, 1, 8, 8, 8)
        # End Procedure2

        with self.tik_instance.if_scope(self.l1_scalar > 0):
            # Procedure3: var = np.sign(prox_var) * np.maximum(np.abs(prox_var) - alpha * l1, 0.0) * lr2
            # Step1: grad_as_temp = abs(prox_var)
            self.tik_instance.vabs(mask, grad_ub, prox_var_ub, repeat_times, 1, 1, 8, 8)
            # Step2: var = alpha * l1
            self.tik_instance.vmuls(mask, var_ub, alpha_ub, self.l1_scalar, repeat_times, 1, 1, 8, 8)
            # Step3: var = grad_as_temp - var
            self.tik_instance.vsub(mask, var_ub, grad_ub, var_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step4: tmp = 0.0
            self.tik_instance.vmuls(mask, tmp_ub, var_ub, 0.0, repeat_times, 1, 1, 8, 8)
            # Step4: var = maximum(var, tmp)
            self.tik_instance.vmax(mask, var_ub, var_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step5: tmp = sign(prox_var)
            #            = abs(prox_var) / (prox_var + 1.18e-38)
            #            = grad_as_temp / (prox_var + 1.18e-38)
            # Step5-1: tmp = prox_var + 1.18e-38
            self.tik_instance.vadds(mask, tmp_ub, prox_var_ub, 1.18e-38, repeat_times, 1, 1, 8, 8)
            # Step5-2: tmp = grad_as_temp / tmp
            if self.vdiv_support:
                self.tik_instance.vdiv(mask, tmp_ub, grad_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            else:
                self.tik_instance.vrec(mask, tmp_ub, tmp_ub, repeat_times, 1, 1, 8, 8)
                self.tik_instance.vmul(mask, tmp_ub, grad_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step6: var = tmp * var
            self.tik_instance.vmul(mask, var_ub, var_ub, tmp_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # Step7: var = var * lr2
            self.tik_instance.vmul(mask, var_ub, var_ub, lr2_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # End Procedure3
        with self.tik_instance.else_scope():
            # Procedure4: var = prox_var * lr2
            self.tik_instance.vmul(mask, var_ub, prox_var_ub, lr2_ub, repeat_times, 1, 1, 1, 8, 8, 8)
            # End Procedure4


# pylint: disable=too-many-arguments,unused-argument,invalid-name
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                            para_check.REQUIRED_OUTPUT,
                            para_check.OPTION_ATTR_BOOL, para_check.KERNEL_NAME)
def sparse_apply_proximal_gradient_descent(var,
                                           alpha,
                                           l1,
                                           l2,
                                           grad,
                                           indices,
                                           var_out,
                                           use_locking=False,
                                           kernel_name="sparse_apply_proximal_gradient_descent"):
    """


    Parameters
    ----------
    var: dict
        Input tensor contains shape and dtype attributes.
        Dtype only support float32.
    alpha: dict
        Input tensor contains shape and dtype attributes.
        Only alpha[0] is used.
        Dtype only support float32.
    l1: dict
        Input tensor contains shape and dtype attributes.
        Only l1[0] is used.
        Dtype only support float32.
    l2: dict
        Input tensor contains shape and dtype attributes.
        Only l2[0] is used.
        Dtype only support float32.
    grad: dict
        Input tensor contains shape and dtype attributes.
        Dtype only support float32.
    indices: dict
        Input tensor contains shape and dtype attributes.
        Dtype only support "int64", "int32".
    var_out: dict
        Output tensor contains shape and dtype attributes.
        Dtype only support float32.
    use_locking: bool
        Default value is "False"
    kernel_name: str
        Kernel name, default value is "sparse_apply_proximal_gradient_descent"

    Returns:
    None
    :param kernel_name:
    :param use_locking:
    :param var_out:
    :param indices:
    :param grad:
    :param l2:
    :param l1:
    :param var:
    :param alpha:
    """
    sparse_apply_proximal_gradient_d = SparseApplyProximalGradientDescent(var, alpha, l1, l2, grad, indices,
                                                                          kernel_name)

    var_shape = var.get("shape")
    var_dtype = var.get("dtype").lower()

    sparse_apply_proximal_gradient_d.add_input("var_in_gm", var_dtype, var_shape)
    sparse_apply_proximal_gradient_d.allocate_scalar_gm("alpha_gm", var_dtype)
    sparse_apply_proximal_gradient_d.allocate_scalar_gm("l1_gm", var_dtype)
    sparse_apply_proximal_gradient_d.allocate_scalar_gm("l2_gm", var_dtype)

    sparse_apply_proximal_gradient_d.add_output("var_out_gm", var_dtype, var_shape)

    sparse_apply_proximal_gradient_d.reserve_ub("var_ub", var_dtype, "var_align_ub")

    sparse_apply_proximal_gradient_d.reserve_ub("alpha_ub", var_dtype, is_scalar=True)
    sparse_apply_proximal_gradient_d.reserve_ub("l1_ub", var_dtype, is_scalar=True)
    sparse_apply_proximal_gradient_d.reserve_ub("l2_ub", var_dtype, is_scalar=True)

    sparse_apply_proximal_gradient_d.reserve_ub("tmp_ub", var_dtype)
    sparse_apply_proximal_gradient_d.reserve_ub("lr2_ub", var_dtype)
    sparse_apply_proximal_gradient_d.reserve_ub("prox_var_ub", var_dtype)
    sparse_apply_proximal_gradient_d.reserve_ub("oct_float_ub", var_dtype, align_name="oct_float_ub")
    sparse_apply_proximal_gradient_d.set_var_rows(var_shape[0])
    sparse_apply_proximal_gradient_d.sparse_apply_operator()
