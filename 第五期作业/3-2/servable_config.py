import numpy as np
from mindspore_serving.worker import register
from PIL import Image


def resnet50_trans_datatype(x):
    """define preprocess, image to numpy"""
    img = Image.open(x)
    np_img = np.array(img)  # (224, 224, 3)
    final_img = np_img.transpose(2, 0, 1)  # (3, 224, 224)
    return final_img


register.declare_servable(servable_file="resnet_hymenoptera_MindIR_model-5_15.mindir", model_format="MindIR", with_batch_dim=False)


# register resnet50_common method in resnet50
@register.register_method(output_names=["y"])
def resnet50_common(x):
    """method resnet50_common data flow definition, only call model inference"""
    y = register.call_servable(x)
    return y


# register resnet50_cast method in resnet50
@register.register_method(output_names=["y"])
def resnet50_cast(x):  # x: picture's load path
    """method resnet50_cast data flow definition, only call preprocess and model inference"""
    x = register.call_preprocess(resnet50_trans_datatype, x)
    y = register.call_servable(x)
    return y
