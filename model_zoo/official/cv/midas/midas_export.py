from src.midas_net import MidasNet
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from src.utils.transforms import Resize, NormalizeImage, PrepareForNet
import argparse
from mindspore import context
import cv2
import glob
import os
import mindspore.ops as ops
import src.util as util
from mindspore import Tensor
from mindspore import dtype as mstype
from src.config import config


def export():
    print("initialize")
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=2, save_graphs=False, )
    net = MidasNet()
    param_dict = load_checkpoint(config.model_path)
    load_param_into_net(net, param_dict)
    img_input_1 = Resize(config.img_width,
                         config.img_height,
                         resize_target=config.resize_target,
                         keep_aspect_ratio=config.keep_aspect_ratio,
                         ensure_multiple_of=config.ensure_multiple_of,
                         resize_method=config.resize_method,
                         image_interpolation_method=cv2.INTER_CUBIC, )
    img_input_2 = NormalizeImage(mean=config.nm_img_mean, std=config.nm_img_std)
    img_input_3 = PrepareForNet()
    # get input
    img_names = glob.glob(os.path.join(config.input_path, "*"))
    num_images = len(img_names)
    # create output folder
    os.makedirs(config.output_path, exist_ok=True)

    print("start processing")
    expand_dims = ops.ExpandDims()
    resize_bilinear = ops.ResizeBilinear
    squeeze = ops.Squeeze()
    for ind, img_name in enumerate(img_names):
        print("  processing {} ({}/{})".format(img_name, ind + 1, num_images))
        # input

        img = util.read_image(img_name)
        img_input = img_input_1({"image": img})
        img_input = img_input_2(img_input)
        img_input = img_input_3(img_input)["image"]
        sample = Tensor(img_input, mstype.float32)
        sample = expand_dims(sample, 0)
        prediction = net(sample)
        prediction = expand_dims(prediction, 1)
        prediction = resize_bilinear((img.shape[:2]))(prediction)
        prediction = squeeze(prediction).asnumpy()
        # output
        filename = os.path.join(
            output_path, os.path.splitext(os.path.basename(img_name))[0]
        )
        util.write_depth(filename, prediction, bits=2)

    print("finished")


if __name__ == "__main__":
    export()
