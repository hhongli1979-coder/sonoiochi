import argparse
import os
import numpy as np
import mindspore as ms
from mindspore import Tensor
from mindspore.train.serialization import load_checkpoint, load_param_into_net, export
from src.yolo import YOLOV3DarkNet53
from src.config import ConfigYOLOV3DarkNet53


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YoloV3darknet53_export")
    parser.add_argument('--ckpt_file', type=str, default='', help='YoloV3Darknet ckpt file')
    parser.add_argument('--output_file', type=str, default='', help='YoloV3Darknet output air format file')
    args = parser.parse_args()

    net = YOLOV3DarkNet53(is_training=False)
    net.config = ConfigYOLOV3DarkNet53

    if os.path.isfile(args.ckpt_file):
        param_dict = load_checkpoint(args.ckpt_file)
        param_dict_new = dict()
        for key, values in param_dict.items():
            if key.startswith('moments.'):
                continue
            elif key.startswith('yolo_network.'):
                param_dict_new[key[13:]] = values
            else:
                param_dict_new[key] = values
        load_param_into_net(net, param_dict_new)
        print("Loading complete!")
    else:
        assert FileNotFoundError("{} not exists or not a ckpt file".format(args.ckpt_file))
        exit()
    img = Tensor(np.random.uniform(low=0.0, high=1.0, size=[1, 3, 416, 416]), dtype=ms.float32)
    img_shape = Tensor(tuple(net.config.test_img_shape), dtype=ms.float32)
    print("Start export!")
    export(net, img, img_shape, file_name=args.output_file, file_format='AIR')
    print("Success!")
