import os
from argparse import ArgumentParser
import time

# mindspore lib
from mindspore.train.serialization import load_param_into_net, \
    load_checkpoint
from mindspore import context


import cv2
import numpy as np

from show import Colorize_cityscapes
from util import seed_seed
from model import ERFNet
from dataset import getCityScapesDataLoader_GeneratorDataset


# %%
def infer(network_1, eval_dataloader, ckptPath, output_path_1):
    colorize = Colorize_cityscapes()

    # load model checkpoint
    if ckptPath is None:
        print("no model checkpoint!")
    elif not os.path.exists(ckptPath):
        print("not exist {}".format(ckptPath))
    else:
        print("load model checkpoint {}!".format(ckptPath))
        param_dict = load_checkpoint(ckptPath)
        load_param_into_net(network_1, param_dict)

    all_time = 0
    for index, (images, labels) in enumerate(eval_dataloader):
        labels = 1
        begin = time.time()
        preds = network_1(images)
        end = time.time()
        all_time += end - begin
        preds = np.argmax(preds.asnumpy(), axis=1).astype(np.uint8)
        for i, pred in enumerate(preds):
            colorized_pred = colorize(pred)
            cv2.imwrite(os.path.join(output_path_1, str(index)+"_"+str(i)+".jpg"), \
                colorized_pred)

        print("batch {} done.".format(index))
    print( "%.4f frames per sec" % (eval_dataloader.get_dataset_size()/all_time))

if __name__ == "__main__":

    # python infer.py \
    #   --data_path /home/gpf/cityscapes \
    #   --model_path /home/gpf/log_single_device_work/ERFNet_2-85_496.ckpt \
    #   --output_path /home/gpf/output \
    #   --device_id 0 > log_infer.txt

    parser = ArgumentParser()
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--model_path', type=str)
    parser.add_argument('--output_path', type=str)
    parser.add_argument('--device_id', type=int)

    config = parser.parse_args()
    model_path = config.model_path
    device_id = config.device_id
    data_path = config.data_path
    output_path = config.output_path

    if not os.path.exists(output_path):
        os.mkdir(output_path)

    seed_seed()
    context.set_context(mode=context.GRAPH_MODE)
    context.set_context(device_target="Ascend")
    context.set_context(device_id=device_id)
    context.set_context(save_graphs=False)

    dataloader = getCityScapesDataLoader_GeneratorDataset(data_path, "val", 32, \
        False, 512, False, False, rank_id=0, global_size=1, repeat=1)

    weight_init = "XavierUniform"
    network = ERFNet(20, weight_init, train=False)
    network.set_train(False)

    infer(network, dataloader, model_path, output_path)
