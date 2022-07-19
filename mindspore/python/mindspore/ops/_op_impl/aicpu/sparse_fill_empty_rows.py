"""sparsefillemptyrows op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

sparse_fill_empty_rows_op_info = AiCPURegOp("SparseFillEmptyRows") \
    .fusion_type("OPAQUE") \
    .input(0, "indices", "required") \
    .input(1, "values", "required") \
    .input(2, "dense_shape", "required") \
    .input(3, "default_value", "required")\
    .output(0, "output_indices", "required") \
    .output(1, "output_values", "required") \
    .output(2, "empty_row_indicator", "required") \
    .output(3, "reverse_index_map", "required") \
    .dtype_format(DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, DataType.I8_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I16_Default, DataType.I64_Default, DataType.I16_Default,DataType.I64_Default, DataType.I16_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, DataType.I32_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U8_Default, DataType.I64_Default, DataType.U8_Default, DataType.I64_Default, DataType.U8_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U16_Default, DataType.I64_Default, DataType.U16_Default, DataType.I64_Default, DataType.U16_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U32_Default, DataType.I64_Default, DataType.U32_Default, DataType.I64_Default, DataType.U32_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U64_Default, DataType.I64_Default, DataType.U64_Default, DataType.I64_Default, DataType.U64_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, DataType.F16_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.F32_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, DataType.F64_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default, DataType.BOOL_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, DataType.C64_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, DataType.C128_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .get_op_info()


@op_info_register(sparse_fill_empty_rows_op_info)
def _sparse_fill_empty_rows_aicpu():
    """SparseFillEmptyRows aicpu register"""
    return