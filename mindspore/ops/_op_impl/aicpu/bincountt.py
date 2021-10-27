"""Bincountt op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType
bincountt_op_info = AiCPURegOp("Bincountt") \
    .fusion_type("OPAQUE") \
    .input(0, "array", "required") \
    .input(1, "size", "required") \
    .input(2, "weights", "required") \
    .output(0, "bins", "required") \
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.F32_Default, DataType.F32_Default) \
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.I32_Default, DataType.I32_Default) \
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.F64_Default, DataType.F64_Default) \
    .get_op_info()

@op_info_register(bincountt_op_info)
def _bincountt_aicpu():
    """Bincountt aicpu register"""
    return
