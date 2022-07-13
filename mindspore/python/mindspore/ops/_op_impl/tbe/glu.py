   """GLU op"""
from mindspore.ops.op_info_register import op_info_register, TBERegOp, DataType

glu_op_info = TBERegOp("GLU") \      # 算子信息注册返回值命名为注册文件名 + _op_info
    .fusion_type("ELEMWISE") \        # 新增算子全填写OPAQUE
    .async_flag(False) \
    .binfile_name("glu.so") \
    .compute_cost(10) \
    .kernel_name("glu") \
    .partial_flag(True) \
    .op_pattern("formatAgnostic") \
    .attr("axis", "optional", "int", "all", "-1") \
    .input(0, "x", False, "required", "all") \
    .output(0, "y", False, "required", "all") \
    .dtype_format(DataType.F16_None, DataType.F16_None) \
    .dtype_format(DataType.F32_None, DataType.F32_None) \
    .dtype_format(DataType.F64_None, DataType.F64_None) \
    .get_op_info()


@op_info_register(glu_op_info)
def _glu_tbe():                      # 命名为_ + 注册文件名 + _tbe
    """GLU TBE register"""
Return