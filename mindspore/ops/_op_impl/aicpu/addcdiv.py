"""Addcdiv op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

addcdiv_op_info = AiCPURegOp("Addcdiv") \
    .fusion_type("OPAQUE") \
    .input(0, "input_data", "required") \
    .input(1, "input_x", "required") \
    .input(2, "input_y", "required") \
    .input(3, "value", "required") \
    .output(0, "output", "required") \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.F16_Default,
                  DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F16_Default,
                  DataType.F32_Default) \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.I32_Default,
                  DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.I32_Default,
                  DataType.F32_Default) \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.F16_Default, DataType.F32_Default,
                  DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default,
                  DataType.F32_Default) \
    .get_op_info()


@op_info_register(addcdiv_op_info)
def _addcdiv_aicpu():
    """Addcdiv aicpu register"""
    return
