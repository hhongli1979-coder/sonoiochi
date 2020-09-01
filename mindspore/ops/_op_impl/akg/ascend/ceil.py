"""Ceil op"""
from mindspore.ops.op_info_register import op_info_register, AkgAscendRegOp, DataType as DT

ceil_op_info = AkgAscendRegOp("Ceil") \
    .fusion_type("ELEMWISE") \
    .input(0, "x") \
    .output(0, "y") \
    .dtype_format(DT.F16_Default, DT.F16_Default) \
    .dtype_format(DT.F32_Default, DT.F32_Default) \
    .dtype_format(DT.F16_5HD, DT.F16_5HD) \
    .dtype_format(DT.F32_5HD, DT.F32_5HD) \
    .dtype_format(DT.F16_FracNZ, DT.F16_FracNZ) \
    .dtype_format(DT.F32_FracNZ, DT.F32_FracNZ) \
    .get_op_info()


@op_info_register(ceil_op_info)
def _ceil_akg():
    """Ceil AKG register"""
    return
