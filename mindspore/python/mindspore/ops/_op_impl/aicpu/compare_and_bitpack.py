"""CompareAndBitpack op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

compare_and_bitpack_op_info = AiCPURegOp("CompareAndBitpack") \
    .fusion_type("OPAQUE") \
    .input(0, "x", "required") \
    .input(1, "threshold", "required") \
    .output(0, "y", "required") \
    .dtype_format(DataType.BOOL_Default, DataType.BOOL_Default, DataType.U8_Default) \
    .dtype_format(DataType.I8_Default, DataType.I8_Default, DataType.U8_Default) \
    .dtype_format(DataType.I16_Default, DataType.I16_Default, DataType.U8_Default) \
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.U8_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U8_Default) \
    .dtype_format(DataType.F16_Default, DataType.F16_Default, DataType.U8_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default, DataType.U8_Default) \
    .dtype_format(DataType.F64_Default, DataType.F64_Default, DataType.U8_Default) \
    .get_op_info()


@op_info_register(compare_and_bitpack_op_info)
def _compare_and_bitpack_aicpu():
    """CompareAndBitpack aicpu register"""
    return
