import numpy as np
import datetime

from mindspore import nn, Tensor
from mindspore import Model
from mindspore import context
from mindspore.common import dtype as mstype
from mindspore.train.callback import CheckpointConfig, ModelCheckpoint, TimeMonitor
from mindspore.train.callback import  LossMonitor, SummaryCollector, _InternalCallbackParam

from src.atae_for_train import NetWithLoss, TrainOneStepCell
from src.model import AttentionLstm
from src.load_dataset import load_dataset
from src.config import atae_lstm_cfg as config


if __name__ == '__main__':

    context.set_context(
                        mode=context.GRAPH_MODE,
                        device_target="Ascend",
                        save_graphs=False,
                        #save_graphs_path='./train/graphs/',
                        device_id=1)

    dataset = load_dataset(input_files=config.train_dataset, 
                           batch_size=1)
    step_per_epoch = dataset.get_dataset_size()

    r = np.load(config.word_vector)
    word_vector = r['weight']
    weight = Tensor(word_vector, mstype.float32)

    net = AttentionLstm(config, weight, is_train=True)
    model_with_loss = NetWithLoss(net, batch_size=1)

    epoch_size = 25

    lr = Tensor(nn.warmup_lr(learning_rate=0.012, total_step=step_per_epoch*epoch_size,
                            step_per_epoch=step_per_epoch, warmup_epoch=2), mstype.float32)

    optimizer = nn.Adagrad(net.trainable_params(),
                           learning_rate=0.012,
                           weight_decay=1e-3)
    # optimizer = nn.Momentum(params=net.trainable_params(),
    #                         learning_rate=0.013,
    #                         momentum=0.9,
    #                         weight_decay=1e-3)

    train_net = TrainOneStepCell(model_with_loss, optimizer)

    # time_cb = TimeMonitor(data_size=step_per_epoch)
    # loss_cb = LossMonitor()
    # summary_collector = SummaryCollector(summary_dir='./train/summary_dir')
    # cb = [time_cb, loss_cb, summary_collector]

    config_ck = CheckpointConfig(save_checkpoint_steps=step_per_epoch,
                                keep_checkpoint_max=epoch_size)

    ckpoint_cb = ModelCheckpoint(prefix="atae-lstm", directory="./train/", config=config_ck)
    
    cb_params = _InternalCallbackParam()
    cb_params.train_network = train_net

    cb_params.batch_num = step_per_epoch
    cb_params.epoch_num = epoch_size

    # For each epoch
    cb_params.cur_epoch_num = 0
    cb_params.cur_step_num = 0

    print("start train")
    losses = []
    data_loader = dataset.create_dict_iterator(output_numpy=True, num_epochs=epoch_size)
    for epoch in range(epoch_size):
        for i, data in enumerate(data_loader):
            content = Tensor(data["content"])
            sen_len = Tensor(data["sen_len"])
            aspect = Tensor(data["aspect"])
            solution = Tensor(data["solution"])

            loss = train_net(content, sen_len, aspect, solution)

            if i % 2990 == 0:
                print("================start===================")
                print("Date time: ", datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
                print("epoch: ", epoch + 1, "/", epoch_size)
                print("step: ", i, "/", step_per_epoch)
                print("loss: ", loss)
                print("=================end====================")

            losses.append(loss.asnumpy())
            cb_params.cur_step_num = cb_params.cur_step_num + 1

        cb_params.cur_epoch_num = cb_params.cur_epoch_num + 1
        ckpoint_cb._save_ckpt(cb_params, True)
        print("epoch", epoch + 1, "saved")

    print("train success!")
