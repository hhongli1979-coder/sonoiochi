from tbe.common.register import register_op_compute
from tbe.common.utils import para_check
from tbe import tik

@register_op_compute("AddTik")
@para_check.check_op_params(para_check.REQUIRED_INPUT, para_check.REQUIRED_INPUT,
                                    para_check.REQUIRED_OUTPUT, para_check.KERNEL_NAME)
def add_tik(x1, x2, y, kernel_name="add_tik"):
    tik_instance = tik.Tik()
    x1_shape = x1.get("shape")
    x2_shape = x2.get("shape")
    y_shape = y.get("shape")

    data_A = tik_instance.Tensor("float16", x1_shape, name="x1", scope=tik.scope_gm)
    data_B = tik_instance.Tensor("float16", x2_shape, name="x2", scope=tik.scope_gm)
    data_C = tik_instance.Tensor("float16", y_shape, name="y", scope=tik.scope_gm)
    data_A_ub = tik_instance.Tensor("float16", x1_shape, name="data_A_ub", scope=tik.scope_ubuf)
    data_B_ub = tik_instance.Tensor("float16", x2_shape, name="data_B_ub", scope=tik.scope_ubuf)
    data_C_ub = tik_instance.Tensor("float16", y_shape, name="data_C_ub", scope=tik.scope_ubuf)

    tik_instance.data_move(data_A_ub, data_A, 0, 1, 128 // 16, 0, 0)
    tik_instance.data_move(data_B_ub, data_B, 0, 1, 128 // 16, 0, 0)
    tik_instance.vec_add(128, data_C_ub[0], data_A_ub[0], data_B_ub[0], 1, 8, 8, 8)
    tik_instance.data_move(data_C, data_C_ub, 0, 1, 128 // 16, 0, 0)
    tik_instance.BuildCCE(kernel_name=kernel_name, inputs=[data_A, data_B], outputs=[data_C])

    return tik_instance
