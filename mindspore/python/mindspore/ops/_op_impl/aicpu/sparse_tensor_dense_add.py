"""SparseTensorDenseAdd op"""
from mindspore.ops.op_info_register import op_info_register, AiCPURegOp, DataType

sparse_tensor_dense_add_op_info = AiCPURegOp("SparseTensorDenseAdd") \
    .fusion_type("OPAQUE") \
    .input(0, "x1_indices", "required") \
    .input(1, "x1_values", "required") \
    .input(2, "x1_shape", "required") \
    .input(3, "x2", "required") \
    .output(0, "y", "required") \
    .dtype_format(DataType.I32_Default, DataType.F16_Default, DataType.I32_Default, 
                  DataType.F16_Default, DataType.F16_Default) \             
    .dtype_format(DataType.I32_Default, DataType.F32_Default, DataType.I32_Default, 
                  DataType.F32_Default, DataType.F32_Default) \
    .dtype_format(DataType.I32_Default, DataType.DOUBLE_Default, DataType.I32_Default, 
                  DataType.DOUBLE_Default, DataType.DOUBLE_Default) \
    .dtype_format(DataType.I32_Default, DataType.I8_Default, DataType.I32_Default, 
                  DataType.I8_Default, DataType.I8_Default) \
    .dtype_format(DataType.I32_Default, DataType.I16_Default, DataType.I32_Default, 
                  DataType.I16_Default, DataType.I16_Default) \
    .dtype_format(DataType.I32_Default, DataType.I32_Default, DataType.I32_Default, 
                  DataType.I32_Default, DataType.I32_Default) \
    .dtype_format(DataType.I32_Default, DataType.I64_Default, DataType.I32_Default, 
                  DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I32_Default, DataType.U8_Default, DataType.I32_Default, 
                  DataType.U8_Default, DataType.U8_Default) \
    .dtype_format(DataType.I32_Default, DataType.U16_Default, DataType.I32_Default, 
                  DataType.U16_Default, DataType.U16_Default) \
    .dtype_format(DataType.I32_Default, DataType.U32_Default, DataType.I32_Default, 
                  DataType.U32_Default, DataType.U32_Default) \
    .dtype_format(DataType.I32_Default, DataType.U64_Default, DataType.I32_Default, 
                  DataType.U64_Default, DataType.U64_Default) \
    .dtype_format(DataType.I32_Default, DataType.BOOL_Default, DataType.I32_Default, 
                  DataType.BOOL_Default, DataType.BOOL_Default) \
    .dtype_format(DataType.I64_Default, DataType.F16_Default, DataType.I64_Default, 
                  DataType.F16_Default, DataType.F16_Default) \
    .dtype_format(DataType.I64_Default, DataType.F32_Default, DataType.I64_Default, 
                  DataType.F32_Default, DataType.F32_Default) \
    .dtype_format(DataType.I64_Default, DataType.DOUBLE_Default, DataType.I64_Default, 
                  DataType.DOUBLE_Default, DataType.DOUBLE_Default) \
    .dtype_format(DataType.I64_Default, DataType.I8_Default, DataType.I64_Default, 
                  DataType.I8_Default, DataType.I8_Default) \
    .dtype_format(DataType.I64_Default, DataType.I16_Default, DataType.I64_Default, 
                  DataType.I16_Default, DataType.I16_Default) \
    .dtype_format(DataType.I64_Default, DataType.I32_Default, DataType.I64_Default, 
                  DataType.I32_Default, DataType.I32_Default) \
    .dtype_format(DataType.I64_Default, DataType.I64_Default, DataType.I64_Default, 
                  DataType.I64_Default, DataType.I64_Default) \
    .dtype_format(DataType.I64_Default, DataType.U8_Default, DataType.I64_Default, 
                  DataType.U8_Default, DataType.U8_Default) \
    .dtype_format(DataType.I64_Default, DataType.U16_Default, DataType.I64_Default, 
                  DataType.U16_Default, DataType.U16_Default) \
    .dtype_format(DataType.I64_Default, DataType.U32_Default, DataType.I64_Default, 
                  DataType.U32_Default, DataType.U32_Default) \
    .dtype_format(DataType.I64_Default, DataType.U64_Default, DataType.I64_Default, 
                  DataType.U64_Default, DataType.U64_Default) \
    .dtype_format(DataType.I64_Default, DataType.BOOL_Default, DataType.I64_Default, 
                  DataType.BOOL_Default, DataType.BOOL_Default) \
    .get_op_info()

@op_info_register(sparse_tensor_dense_add_op_info)
def _sparse_tensor_dense_add_aicpu():
    """SparseTensorDenseAdd AiCPU register"""
    return 