import ast
import math
import os
import argparse
import time
from mindspore.train.callback import CheckpointConfig, ModelCheckpoint, TimeMonitor
from mindspore.train.callback._callback import set_cur_net
from src.config import config
from mindspore import context, nn, Tensor, set_seed, Model, save_checkpoint, load_checkpoint, load_param_into_net
from mindspore.context import ParallelMode
from mindspore.communication.management import init, get_rank
from src.dataset import create_dataset_train
from src.lr_generator import get_lr
from src.network import NTS_NET, MyWithLossCell, LossCallBack
parser = argparse.ArgumentParser(description='ntsnet running')
parser.add_argument("--run_distribute", type=ast.literal_eval, default=False, help="Run distribute, default is false.")
parser.add_argument("--pre_trained", type=str, default="", help="Pretrain file path for finetune.")
parser.add_argument("--resnet50_path", type=str, default="", help="Resnet50 pretrained ckpt path.")
parser.add_argument('--dataset_path', type=str, default=None, help='Dataset path')
parser.add_argument("--device_id", type=int, default=0, help="Device id, default is 0.")
parser.add_argument("--device_num", type=int, default=1, help="Use device nums, default is 1.")
args = parser.parse_args()
if __name__ == '__main__':
    set_seed(1)
    # init context
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend", save_graphs=False,device_id=args.device_id)
    rank = 0
    if args.run_distribute:
        device_id = int(os.getenv('DEVICE_ID'))
        context.set_context(device_id=device_id)
        context.set_auto_parallel_context(device_num=args.device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)
        init()
        rank = get_rank()
    local_output_url = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src/output")
    LR = config.LR
    momentum = config.momentum
    WD = config.WD
    batch_size = config.batch_size
    num_train_images = config.num_train_images
    num_epochs = config.num_epochs
    steps_per_epoch = math.ceil(num_train_images / batch_size)
    lr = Tensor(get_lr(global_step=0,
                       lr_init=0,
                       lr_max=LR,
                       warmup_epochs=4,
                       total_epochs=num_epochs,
                       steps_per_epoch=steps_per_epoch))
    resnet50Path = args.resnet50_path
    ntsnet = NTS_NET(topK=6, num_classes=200,resnet50Path=resnet50Path)
    if args.pre_trained != "":
        param_dict = load_checkpoint(args.pre_trained)
        load_param_into_net(ntsnet, param_dict)
    ntsnet.set_train()
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(reduction="mean")
    optimizer = nn.SGD(ntsnet.trainable_params(), learning_rate=lr, momentum=momentum, weight_decay=WD)
    loss_net = MyWithLossCell(ntsnet, loss_fn)
    oneStepNTSNet = nn.TrainOneStepCell(loss_net, optimizer)
    train_data_set = create_dataset_train(train_path = os.path.join(args.dataset_path,"train"), batch_size = batch_size)
    dataset_size = train_data_set.get_batch_size()
    time_cb = TimeMonitor(data_size=dataset_size)
    time_stamp_init = False
    time_stamp_first = 0
    loss_cb = LossCallBack(rank_id=rank,local_output_url=local_output_url)
    cb = [time_cb, loss_cb]
    if config.save_checkpoint:
        ckptconfig = CheckpointConfig(save_checkpoint_steps=config.save_checkpoint_epochs * steps_per_epoch,
                                      keep_checkpoint_max=config.keep_checkpoint_max)
        save_checkpoint_path = os.path.join(local_output_url, "ckpt_" + str(rank) + "/")
        class MyModelCheckpoint(ModelCheckpoint):
            def _save_ckpt(self, cb_params, force_to_save=False):
                if cb_params.cur_step_num == self._last_triggered_step:
                    return
                save_ckpt = self._check_save_ckpt(cb_params, force_to_save)
                step_num_in_epoch = int((cb_params.cur_step_num - 1) % cb_params.batch_num + 1)
                if save_ckpt:
                    cur_ckpoint_file = self._prefix + "-" + str(cb_params.cur_epoch_num) + "_" \
                                       + str(step_num_in_epoch) + ".ckpt"
                    self._manager.update_ckpoint_filelist(self._directory, self._prefix)
                    # keep checkpoint files number equal max number.
                    if self._config.keep_checkpoint_max and 0 < self._config.keep_checkpoint_max <= self._manager.ckpoint_num:
                        self._manager.remove_oldest_ckpoint_file()
                    elif self._config.keep_checkpoint_per_n_minutes and self._config.keep_checkpoint_per_n_minutes > 0:
                        self._cur_time_for_keep = time.time()
                        if (self._cur_time_for_keep - self._last_time_for_keep) \
                                < self._config.keep_checkpoint_per_n_minutes * 60:
                            self._manager.keep_one_ckpoint_per_minutes(self._config.keep_checkpoint_per_n_minutes,
                                                                       self._cur_time_for_keep)
                    global _save_dir
                    _save_dir = self._directory
                    cur_file = os.path.join(self._directory, cur_ckpoint_file)
                    self._last_time_for_keep = time.time()
                    self._last_triggered_step = cb_params.cur_step_num
                    if context.get_context("enable_ge"):
                        set_cur_net(cb_params.train_network)
                        cb_params.train_network.exec_checkpoint_graph()
                    network = self._config.saved_network if self._config.saved_network is not None else cb_params.train_network
                    save_checkpoint(network, cur_file, self._config.integrated_save,
                                    self._config.async_save)
                    self._latest_ckpt_file_name = cur_file
        ckpoint_cb = MyModelCheckpoint(prefix=config.prefix, directory=save_checkpoint_path, config=ckptconfig)
        cb += [ckpoint_cb]
    model = Model(oneStepNTSNet,amp_level="O3",keep_batchnorm_fp32=False)
    model.train(config.num_epochs, train_data_set, callbacks=cb, dataset_sink_mode=True)



