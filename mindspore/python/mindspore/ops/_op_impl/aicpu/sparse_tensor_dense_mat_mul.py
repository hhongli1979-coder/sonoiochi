from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

sparse_tensor_dense_mat_mul_op_info = AiCPURegOp("SparseTensorDenseMatmul") \
    .fusion_type("OPAQUE")\
    .attr("adjoint_st", "bool")\
    .attr("adjoint_dt", "bool")\
    .input(0, "indices", "required")\
    .input(1, "values", "required")\
    .input(2, "sparse_shape", "required")\
    .input(3, "dense", "required")\
    .output(0, "output", "required")\
    .dtype_format(DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.F32_Default, DataType.F32_Default)\
    .dtype_format(DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, DataType.C64_Default, DataType.C64_Default)\
    .dtype_format(DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, DataType.F64_Default, DataType.F64_Default)\
    .dtype_format(DataType.I64_Default, DataType.F64_Default, DataType.I64_Default, DataType.C128_Default, DataType.C128_Default)\
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default)\
    .dtype_format(DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, DataType.I32_Default, DataType.I32_Default)\
    .dtype_format(DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, DataType.F32_Default, DataType.C64_Default)\
    .dtype_format(DataType.I64_Default, DataType.C64_Default, DataType.I64_Default, DataType.C64_Default, DataType.C64_Default)\
    .dtype_format(DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, DataType.F64_Default, DataType.C128_Default)\
    .dtype_format(DataType.I64_Default, DataType.C128_Default, DataType.I64_Default, DataType.C128_Default, DataType.C128_Default)\
    .dtype_format(DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, DataType.F16_Default, DataType.F16_Default)\
    .dtype_format(DataType.I32_Default, DataType.F32_Default, DataType.I64_Default, DataType.F32_Default, DataType.F32_Default)\
    .dtype_format(DataType.I32_Default, DataType.F32_Default, DataType.I64_Default, DataType.C64_Default, DataType.C64_Default)\
    .dtype_format(DataType.I32_Default, DataType.F64_Default, DataType.I64_Default, DataType.F64_Default, DataType.F64_Default)\
    .dtype_format(DataType.I32_Default, DataType.F64_Default, DataType.I64_Default, DataType.C128_Default, DataType.C128_Default)\
    .dtype_format(DataType.I32_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, DataType.I64_Default)\
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.I64_Default, DataType.I32_Default, DataType.I32_Default)\
    .dtype_format(DataType.I32_Default, DataType.C64_Default, DataType.I64_Default, DataType.F32_Default, DataType.C64_Default)\
    .dtype_format(DataType.I32_Default, DataType.C64_Default, DataType.I64_Default, DataType.C64_Default, DataType.C64_Default)\
    .dtype_format(DataType.I32_Default, DataType.C128_Default, DataType.I64_Default, DataType.F64_Default, DataType.C128_Default)\
    .dtype_format(DataType.I32_Default, DataType.C128_Default, DataType.I64_Default, DataType.C128_Default, DataType.C128_Default)\
    .dtype_format(DataType.I32_Default, DataType.F16_Default, DataType.I64_Default, DataType.F16_Default, DataType.F16_Default)\
    .get_op_info()
@op_info_register(sparse_tensor_dense_mat_mul_op_info)
def _sparse_tensor_dense_mat_mul_aicpu():
    """SparseTensorDenseMatmul aicpu register"""
    return

