from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

sparse_split_op_info = AiCPURegOp("SparseSplit") \
    .fusion_type("OPAQUE") \
    .attr("num_split", "int")\
    .input(0, "split_dim", "required") \
    .input(1, "indices", "required") \
    .input(2, "values", "required") \
    .input(3, "shape", "required") \
    .output(0, "y_indices", "dynamic") \
    .output(1, "y_values", "dynamic") \
    .output(2, "y_shape", "dynamic") \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, DataType.I64_Default, DataType.I8_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I16_Default, DataType.I64_Default, DataType.I64_Default, DataType.I16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, DataType.I64_Default, DataType.I32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U8_Default, DataType.I64_Default, DataType.I64_Default, DataType.U8_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U16_Default, DataType.I64_Default, DataType.I64_Default, DataType.U16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U32_Default, DataType.I64_Default, DataType.I64_Default, DataType.U32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.U64_Default, DataType.I64_Default, DataType.I64_Default, DataType.U64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, DataType.I64_Default, DataType.F16_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.I64_Default, DataType.F32_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, DataType.I64_Default, DataType.F64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default, DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, DataType.I64_Default, DataType.C64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, DataType.I64_Default, DataType.C128_Default, DataType.I64_Default) \
    .get_op_info()


@op_info_register(sparse_split_op_info)
def _sparse_split_aicpu():
    """SparseSplit aicpu register"""
    return
