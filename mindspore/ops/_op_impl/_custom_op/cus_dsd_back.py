from mindspore.ops import prim_attr_register, PrimitiveWithInfer
import mindspore.ops as ops

class DSDGrad(PrimitiveWithInfer):
    """
    The definition of the CusSquare primitive.
    """
    @prim_attr_register
    def __init__(self):
        self.init_prim_io_names(inputs=['w1_gm', 'w2_gm', 'v_gm', 'a_gm', 'd_a_gm'],outputs=['d_w1_gm', 'd_w2_gm', 'd_v_gm'])
        # self.add_prim_attr('_custom_op_flag', True)
        from src.dsd_back_impl import dsdbpropimpl # Import the entry function of the kernel implementation from relative path or PYTHONPATH.

    def infer_shape(self, input_w1_shape, input_w2_shape, input_v_shape, input_a_shape, input_da_shape):
        return input_w1_shape, input_w2_shape, input_v_shape

    def infer_dtype(self, data_dtype1, data_dtype2, data_dtype3, data_dtype4, data_dtype5):
        return data_dtype1, data_dtype1, data_dtype1