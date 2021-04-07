from mindspore.ops import prim_attr_register, PrimitiveWithInfer
import mindspore.ops as ops


class DSDMatmul(PrimitiveWithInfer):
    """
    The definition of the CusSquare primitive.
    """
    @prim_attr_register
    def __init__(self):
        self.init_prim_io_names(inputs=['input_w1', 'input_w2', 'input_v'],outputs=['output_y'])
        from src.dsd_impl import DSDMatmulimpl # Import the entry function of the kernel implementation from relative path or PYTHONPATH.

    def infer_shape(self, input_w1_shape, input_w2_shape, input_v_shape):
        batch_size = input_w1_shape[0]
        head = input_w1_shape[1]
        block_num = input_w1_shape[2]
        block_size = input_w1_shape[4] * 16
        head_size = input_w1_shape[3] * 16
        global_size = input_w2_shape[3] * 16
        v_embedding = input_v_shape[1] * 16 // head
        seq_len = input_v_shape[0] * 16 // batch_size
        return (batch_size, head, v_embedding // 16, seq_len//16, 16, 16)
        # return (1,2,8,64,16,16)

    def infer_dtype(self, data_dtype1, data_dtype2, data_dtype3):
        return data_dtype1
    
    def get_bprop(self):
        from src.cus_dsd_back import DSDGrad
        def bprop(w1_gm, w2_gm, v_gm, out, dout):
            # w1_gm, w2_gm, v_gm = data
            d_w1_gm, d_w2_gm, d_v_gm =DSDGrad()(w1_gm, w2_gm, v_gm, out, dout)
            return d_w1_gm, d_w2_gm, d_v_gm
        return bprop