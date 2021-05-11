# -*- coding: utf-8 -*
"""import"""
import os
os.environ['GLOG_v']="3"


import numpy as np

from src.utils import args

from mindspore.dataset import MindDataset


from mindspore import context


from mindspore.train.serialization import load_checkpoint, load_param_into_net

from src.config import bertcfg
from src.models.roberta_one_sent_classification_en import RobertaOneSentClassificationEn

def model_from_params(params_dict,is_training=True):
    """
    :param params_dict:
    :return:
    """
    model = RobertaOneSentClassificationEn(params_dict,is_training)
    return model



if __name__ == "__main__":
    args = args.build_common_arguments()
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=0)
    task_name = args.job
    MINDRECORD_FILE_PATH = args.data_url + task_name + "/" + task_name + "_" + 'dev' + ".mindrecord"
    ds_eval = MindDataset(MINDRECORD_FILE_PATH, num_parallel_workers=8).batch(32, True,
    8).create_dict_iterator()


    model_eval = model_from_params(bertcfg, False).bert
    param_dict = load_checkpoint(args.ckpt)
    load_param_into_net(model_eval, param_dict)
    total=0
    total_acc=0
    for i in ds_eval:
        logits = model_eval(i['src_ids'], i['sent_ids'], i['mask_ids']).asnumpy()
        preds = np.argmax(logits, axis=1).reshape(-1)
        labels = i['label'].asnumpy().reshape(-1)
        acc = (preds == labels).mean()
        total += 1
        total_acc += acc
    print(total_acc / total)

