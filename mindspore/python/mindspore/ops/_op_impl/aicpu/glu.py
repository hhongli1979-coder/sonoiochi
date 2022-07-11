"""GLU op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

glu_op_info = AiCPURegOp("GLU")                               \
    .fusion_type("OPAQUE")                                    \
    .attr("axis", "int")                                      \
    .input(0, "x", "required")                                \
    .output(0, "y", "required")                               \
    .dtype_format(DataType.F16_Default, DataType.F16_Default) \
    .dtype_format(DataType.F32_Default, DataType.F32_Default) \
    .dtype_format(DataType.F64_Default, DataType.F64_Default) \
    .get_op_info()

@op_info_register(glu_op_info)
def _glu_aicpu():
    """GLU aicpu register"""
    return

