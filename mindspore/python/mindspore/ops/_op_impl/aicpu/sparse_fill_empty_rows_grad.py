"""sparsefillemptyrowsgrad op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

sparse_fill_empty_rows_grad_op_info = AiCPURegOp("SparseFillEmptyRowsGrad") \
    .fusion_type("OPAQUE") \
    .input(0, "reverse_index_map", "required") \
    .input(1, "grad_values", "required") \
    .output(0, "y_values", "required") \
    .output(1, "y_default_value", "required") \
    .dtype_format(DataType.I64_Default, DataType.I8_Default, DataType.I8_Default, DataType.I8_Default) \
    .dtype_format(DataType.I64_Default, DataType.I16_Default, DataType.I16_Default, DataType.I16_Default) \
    .dtype_format(DataType.I64_Default, DataType.I32_Default, DataType.I32_Default, DataType.I32_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U8_Default, DataType.U8_Default, DataType.U8_Default) \
    .dtype_format(DataType.I64_Default, DataType.U16_Default, DataType.U16_Default, DataType.U16_Default,) \
    .dtype_format(DataType.I64_Default, DataType.U32_Default, DataType.U32_Default, DataType.U32_Default) \
    .dtype_format(DataType.I64_Default, DataType.U64_Default, DataType.U64_Default, DataType.U64_Default) \
    .dtype_format(DataType.I64_Default, DataType.F16_Default, DataType.F16_Default, DataType.F16_Default ) \
    .dtype_format(DataType.I64_Default, DataType.F32_Default, DataType.F32_Default, DataType.F32_Default ) \
    .dtype_format(DataType.I64_Default, DataType.F64_Default, DataType.F64_Default, DataType.F64_Default) \
    .dtype_format(DataType.I64_Default, DataType.BOOL_Default, DataType.BOOL_Default, DataType.BOOL_Default) \
    .dtype_format(DataType.I64_Default, DataType.C64_Default, DataType.C64_Default, DataType.C64_Default) \
    .dtype_format(DataType.I64_Default, DataType.C128_Default, DataType.C128_Default, DataType.C128_Default) \
    .get_op_info()

@op_info_register(sparse_fill_empty_rows_grad_op_info)
def _sparse_fill_empty_rows_grad_aicpu():
    """SparseFillEmptyRowsGrad aicpu register"""
    return