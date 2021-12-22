"""DiagPart op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

diag_part_op_info = AiCPURegOp("DiagPart") \
    .fusion_type("OPAQUE") \
    .input(0, "x", "required") \
    .output(0, "y", "required") \
    .dtype_format(DataType.F16_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default) \
    .dtype_format(DataType.I32_Default, DataType.I32_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.F64_Default, DataType.F64_Default) \
    .dtype_format(DataType.C64_Default, DataType.C64_Default) \
    .dtype_format(DataType.C128_Default, DataType.C128_Default) \
    .get_op_info()

@op_info_register(diag_part_op_info)
def _diag_part_aicpu():
    """DiagPart aicpu register"""
    return