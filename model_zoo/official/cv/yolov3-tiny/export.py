import os
import numpy as np

import mindspore as ms
from mindspore import context, Tensor
from mindspore.train.serialization import export, load_checkpoint

from src.yolo_tiny import YOLOV3_Tiny
from model_utils.config import config

def run_export():
    devid = int(os.getenv('DEVICE_ID', '0'))
    context.set_context(mode=context.GRAPH_MODE, device_target=config.device_target, device_id=devid)

    network = YOLOV3_Tiny(training=False)
    load_checkpoint(config.ckpt_file, network)
    network.set_train(False)

    shape = [config.batch_size, 3] + config.test_img_shape
    input_data = Tensor(np.zeros(shape), ms.float32)

    export(network, input_data, file_name=config.file_name, file_format=config.file_format)

if __name__ == "__main__":
    run_export()

