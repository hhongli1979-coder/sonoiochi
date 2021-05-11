# -*- coding: utf-8 -*
"""import"""
import os
os.environ['GLOG_v']="3"
device_id = int(os.getenv('DEVICE_ID', 0))
device_num = int(os.getenv('RANK_SIZE', 0))
from src.common.register import RegisterSet
from src.data.data_set import DataSet
import logging
from src.utils import args
from src.training.optimizer import CustomWarmUpLR
from mindspore.dataset import MindDataset
import mindspore.nn as nn
import mindspore
from mindspore.nn.optim import AdamWeightDecay

from mindspore.train.model import Model
from mindspore.train.callback import LossMonitor, TimeMonitor

from mindspore import context
from mindspore.communication.management import init
from mindspore.context import ParallelMode

from mindspore.train.serialization import load_checkpoint, load_param_into_net
from src.config import sstcfg, semcfg, bertcfg
from src.models.roberta_one_sent_classification_en import RobertaOneSentClassificationEn

def dataset_reader_from_params(params_dict):
    """
    :param params_dict:
    :return:
    """
    dataset_reader = DataSet(params_dict)
    dataset_reader.build()

    return dataset_reader


def model_from_params(params_dict, ds, epoch_num,is_training=True):
    """
    :param params_dict:
    :return:
    """
    opt_params = params_dict.get("optimization", None)
    num_train_examples = 0
    # 按配置计算warmup_steps
    if opt_params and opt_params.__contains__("warmup_steps"):
        batch_size_train = ds.get_batch_size()
        max_train_steps = ds.get_dataset_size() * epoch_num
        num_train_examples = batch_size_train * max_train_steps

        warmup_steps = opt_params.get("warmup_steps", 0)

        if warmup_steps == 0:
            warmup_proportion = opt_params.get("warmup_proportion", 0.1)
            warmup_steps = int(max_train_steps * warmup_proportion)

        logging.info("Num train examples: %d" % num_train_examples)
        logging.info("Max train steps: %d" % max_train_steps)
        logging.info("Num warmup steps: %d" % warmup_steps)

        opt_params = {}
        opt_params["warmup_steps"] = warmup_steps
        opt_params["max_train_steps"] = max_train_steps
        opt_params["num_train_examples"] = num_train_examples

        # combine params dict
        params_dict["optimization"].update(opt_params)

    model = RobertaOneSentClassificationEn(bertcfg,is_training)
    return model


def build_trainer(params_dict, dataset_reader, model, num_train_examples=0):
    """build trainer"""
    trainer_name = params_dict.get("type", "CustomTrainer")
    trainer_class = RegisterSet.trainer.__getitem__(trainer_name)
    params_dict["num_train_examples"] = num_train_examples
    trainer = trainer_class(params=params_dict, data_set_reader=dataset_reader, model_class=model)
    return trainer

def build_optimizer(model_params_dict, params):
    opt_params = model_params_dict.get("optimization", "")
    lr_schedule = CustomWarmUpLR(learning_rate=opt_params.get('learning_rate', 3e-5), \
            warmup_steps=opt_params.get('warmup_steps', 1), max_train_steps=opt_params.get('max_train_steps', 1))
    return AdamWeightDecay(params, learning_rate=lr_schedule, eps=1e-6)


if __name__ == "__main__":
    epoch_num = 10
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", device_id=device_id)

    if device_num > 1:
        init()
        context.set_auto_parallel_context(device_num=device_num,
                                      parallel_mode=ParallelMode.DATA_PARALLEL,
                                      gradients_mean=True)
        

    args = args.build_common_arguments()
    task_name = args.job
    param_dict = None
    if task_name == "SST-2":
        param_dict = sstcfg
    if task_name == "Sem-L":
        param_dict = semcfg
    MINDRECORD_FILE_PATH = args.data_url + task_name+"/" + task_name + "_" + 'train' + ".mindrecord"

    if device_num > 0:
        import moxing as mox 
        fp = '/cache/data/'+str(device_id)+'/'
        mox.file.copy_parallel(args.data_url + task_name+"/", fp)
        ds = MindDataset(fp + task_name + "_" + 'train' + ".mindrecord", num_parallel_workers=8, shuffle=True, num_shards=device_num, shard_id=device_id).batch(24,True,8)
    else:
        ds = MindDataset(MINDRECORD_FILE_PATH, num_parallel_workers=8, shuffle=True).batch(24,True,8)

    model_params_dict = param_dict.get("model", "")

    model_with_loss = model_from_params(model_params_dict, ds, epoch_num)

    weights = load_checkpoint('roberta.ckpt')
    unloaded = load_param_into_net(model_with_loss, weights)
    print(unloaded)


    logging.info("Weights loaded")
    optimizer = build_optimizer(model_params_dict, model_with_loss.trainable_params())
    train_network = nn.TrainOneStepCell(model_with_loss, optimizer)
    train_network.set_train()
    model = Model(train_network)
    tm=TimeMonitor()
    lm=LossMonitor()

    model.train(epoch_num, ds, callbacks=[tm,lm], dataset_sink_mode=True)

    try:
        mindspore.save_checkpoint(model_with_loss.bert,'/cache/model.ckpt')
    except:
        pass
  
    if device_id == 0 :
        try:
            logging.info("copy file")
            mox.file.copy_parallel('/cache/', args.train_url+task_name)
            mox.file.copy_parallel('/tmp/log/', args.train_url+task_name+"/tmp")
        except:
            pass


    os._exit(0)