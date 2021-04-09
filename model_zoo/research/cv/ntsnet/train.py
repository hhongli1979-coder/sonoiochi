import math
import os
import argparse
import time

from mindspore.train.callback import CheckpointConfig, ModelCheckpoint, TimeMonitor, Callback
from mindspore.train.callback._callback import set_cur_net

from src.config import config
from mindspore import context, nn, Tensor, set_seed, Model, save_checkpoint
from mindspore.context import ParallelMode
from mindspore.communication.management import init, get_rank


from src.dataset import create_dataset_train
from src.lr_generator import get_lr
from src.network import NTS_NET, MyWithLossCell
import moxing as mox

device_id = int(os.getenv('DEVICE_ID'))
device_num = int(os.getenv('RANK_SIZE'))




local_input_url = '/cache/data' + str(device_id)
local_output_url = '/cache/ckpt' + str(device_id)

parser = argparse.ArgumentParser(description='ntsnet cloud running')
parser.add_argument('--device_target', type=str, default='Ascend', choices=('Ascend', 'GPU'),
                        help='device where the code will be implemented (default: Ascend)')
# parser.add_argument('--device_id', type=int, default=0, help='device id of GPU or Ascend. (Default: 0)')
parser.add_argument('--data_url', required=True, default=None, help='Location of data.')
parser.add_argument('--train_url', required=True, default=None, help='Location of training outputs.')


args = parser.parse_args()


context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target, save_graphs=False)  # 3.8修改 mode改为graph
context.set_context(device_id=device_id)


if device_num > 1:
        init()  # 3.8修改
        context.set_auto_parallel_context(device_num=device_num,
                                          global_rank=device_id,  # 3.8修改 添加global_rank
                                          parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)

# download dataset from obs to cache
mox.file.copy_parallel(src_url=args.data_url, dst_url=local_input_url)

LR = config.LR
momentum = config.momentum
WD = config.WD
batch_size = config.batch_size
num_train_images = config.num_train_images
num_epochs = config.num_epochs
steps_per_epoch = math.ceil(num_train_images/batch_size)
lr = Tensor(get_lr(global_step=0,
                   lr_init=0,
                   lr_max=LR,
                   warmup_epochs=4,
                   total_epochs=num_epochs,
                   steps_per_epoch=steps_per_epoch))



if __name__ == '__main__':
    set_seed(1)

    resnet50Path = os.path.join(local_input_url,"resnet50_top.ckpt")
    ntsnet = NTS_NET(topK=6, num_classes=200,resnet50Path=resnet50Path)
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(reduction="mean")
    optimizer = nn.SGD(ntsnet.trainable_params(), learning_rate=lr, momentum=momentum, weight_decay=WD)
    loss_net = MyWithLossCell(ntsnet, loss_fn)
    oneStepNTSNet = nn.TrainOneStepCell(loss_net, optimizer)



    train_data_set = create_dataset_train(train_path = os.path.join(local_input_url,"CUB_200_2011/train"), batch_size = batch_size)
    dataset_size = train_data_set.get_batch_size()
    rank = get_rank()
    time_cb = TimeMonitor(data_size=dataset_size)
    time_stamp_init = False
    time_stamp_first = 0


    class LossCallBack(Callback):
        """
        Monitor the loss in training.

        If the loss is NAN or INF terminating training.

        Note:
            If per_print_times is 0 do not print loss.

        Args:
            per_print_times (int): Print loss every times. Default: 1.
        """

        def __init__(self, per_print_times=1, rank_id=0, local_output_url="./"):
            super(LossCallBack, self).__init__()
            if not isinstance(per_print_times, int) or per_print_times < 0:
                raise ValueError("print_step must be int and >= 0.")
            self._per_print_times = per_print_times
            self.count = 0
            self.rpn_loss_sum = 0
            self.rpn_cls_loss_sum = 0
            self.rpn_reg_loss_sum = 0
            self.rank_id = rank_id
            self.local_output_url = local_output_url

            global time_stamp_init, time_stamp_first
            if not time_stamp_init:
                time_stamp_first = time.time()
                time_stamp_init = True

        def step_end(self, run_context):
            cb_params = run_context.original_args()
            rpn_loss = cb_params.net_outputs.asnumpy()


            self.count += 1
            self.rpn_loss_sum += float(rpn_loss)


            cur_step_in_epoch = (cb_params.cur_step_num - 1) % cb_params.batch_num + 1

            if self.count >= 1:
                global time_stamp_first
                time_stamp_current = time.time()
                rpn_loss = self.rpn_loss_sum / self.count

                loss_file = open(os.path.join(self.local_output_url, config.lossLogName), "a+")
                loss_file.write("%lu epoch: %s step: %s ,rpn_loss: %.5f" %
                                (time_stamp_current - time_stamp_first, cb_params.cur_epoch_num, cur_step_in_epoch,
                                 rpn_loss))
                loss_file.write("\n")
                loss_file.close()
                if device_num == 1 or device_id == 0:
                    mox.file.copy_parallel(src_url=os.path.join(self.local_output_url, config.lossLogName),
                                           dst_url=os.path.join(args.train_url,config.lossLogName))


    loss_cb = LossCallBack(rank_id=rank,local_output_url=local_output_url)
    cb = [time_cb, loss_cb]



    if config.save_checkpoint:
        ckptconfig = CheckpointConfig(save_checkpoint_steps=config.save_checkpoint_epochs * steps_per_epoch,
                                      keep_checkpoint_max=config.keep_checkpoint_max)
        save_checkpoint_path = os.path.join(local_output_url, "ckpt_" + str(rank) + "/")
        class MyModelCheckpoint(ModelCheckpoint):
            def _save_ckpt(self, cb_params, force_to_save=False):
                """Save checkpoint files."""
                if cb_params.cur_step_num == self._last_triggered_step:
                    return

                save_ckpt = self._check_save_ckpt(cb_params, force_to_save)
                step_num_in_epoch = int((cb_params.cur_step_num - 1) % cb_params.batch_num + 1)

                if save_ckpt:
                    cur_ckpoint_file = self._prefix + "-" + str(cb_params.cur_epoch_num) + "_" \
                                       + str(step_num_in_epoch) + ".ckpt"
                    # update checkpoint file list.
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

                    # generate the new checkpoint file and rename it.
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
                    if device_num == 1 or device_id == 0:
                        mox.file.copy_parallel(src_url=cur_file,dst_url=os.path.join(args.train_url,cur_ckpoint_file))


        ckpoint_cb = MyModelCheckpoint(prefix=config.prefix, directory=save_checkpoint_path, config=ckptconfig)
        cb += [ckpoint_cb]


    model = Model(oneStepNTSNet,amp_level="O3",keep_batchnorm_fp32=False)
    model.train(config.num_epochs, train_data_set, callbacks=cb, dataset_sink_mode=True)




