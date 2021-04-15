import numpy as np
from mindspore_serving.worker import register


def sub_trans_datatype(x1, x2):
    """define preprocess, this example has two input and two output"""
    return x1.astype(np.float32), x2.astype(np.float32)


# when with_batch_dim is set to False, only 2x2 sub is supported
# when with_batch_dim is set to True(default), Nx2 sub is supported, while N is viewed as batch
# float32 inputs/outputs
register.declare_servable(servable_file="tensor_sub.mindir", model_format="MindIR", with_batch_dim=False)


# register sub_common method in sub
@register.register_method(output_names=["y"])
def sub_common(x1, x2):  # only support float32 inputs
    """method sub_common data flow definition, only call model inference"""
    y = register.call_servable(x1, x2)
    return y


# register sub_cast method in sub
@register.register_method(output_names=["y"])
def sub_cast(x1, x2):
    """method sub_cast data flow definition, only call preprocess and model inference"""
    x1, x2 = register.call_preprocess(sub_trans_datatype, x1, x2)  # cast input to float32
    y = register.call_servable(x1, x2)
    return y
