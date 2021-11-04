"""Addcdiv op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

addcdiv_op_info = TBERegOp("Addcdiv") \
    .fusion_type("ELEMWISE") \
    .async_flag(False) \
    .binfile_name("addcdiv.so") \
    .compute_cost(10) \
    .kernel_name("addcdiv") \
    .partial_flag(True) \
    .is_dynamic_format(True) \
    .input(0, "input_data", False, "required", "all") \
    .input(1, "input_x", False, "required", "all") \
    .input(2, "input_y", False, "required", "all") \
    .input(3, "value", False, "required", "all") \
    .output(0, "output", False, "required", "all") \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F16_Default, DataType.F32_Default) \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.I32_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.I32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.F32_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default) \
    .get_op_info()


@op_info_register(addcdiv_op_info)
def _addcdiv_tbe():
    """Addcdiv TBE register"""
    return
