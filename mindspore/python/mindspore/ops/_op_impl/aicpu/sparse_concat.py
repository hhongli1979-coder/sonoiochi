"""SparseConcat op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

sparse_concat_op_info = AiCPURegOp("SparseConcat") \
    .fusion_type("OPAQUE") \
    .attr("concat_dim", "int")\
    .attr("N", "int")\
    .input(0, "indices", "dynamic") \
    .input(1, "values", "dynamic") \
    .input(2, "shapes", "dynamic") \
    .output(0, "y_indices", "required") \
    .output(1, "y_values", "required") \
    .output(2, "y_shape", "required") \
    .dtype_format(DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.F32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.F16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I8_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I16_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U16_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.U16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U8_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.U8_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.F64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.C64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, \
    DataType.I64_Default, DataType.C128_Default, DataType.I64_Default) \
    .get_op_info()


@op_info_register(sparse_concat_op_info)
def _sparse_concat_aicpu():
    """SparseConcat aicpu register"""
    return
