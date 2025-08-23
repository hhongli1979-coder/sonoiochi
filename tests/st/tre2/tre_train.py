import os
import numpy as np

import mindspore
from mindspore.common.initializer import Normal
from mindspore.dataset import MnistDataset, vision
from mindspore import nn
from mindspore.train import Model, CheckpointConfig, ModelCheckpoint, Callback, TrainFaultTolerance
import mindspore.dataset.transforms as transforms
import mindspore as ms

mindspore.set_deterministic(True)
mindspore.set_seed(1)
np.random.seed(1)

mindspore.set_context(mode=mindspore.GRAPH_MODE)


# 创建训练数据集
def create_dataset(data_path, batch_size=32):
    train_dataset = MnistDataset(data_path, shuffle=False)
    image_transforms = [
        vision.Rescale(1.0 / 255.0, 0),
        vision.Resize(size=(32, 32)),
        vision.HWC2CHW()
    ]
    train_dataset = train_dataset.map(image_transforms, input_columns='image')
    train_dataset = train_dataset.map(transforms.TypeCast(mindspore.int32), input_columns='label')
    train_dataset = train_dataset.batch(batch_size, drop_remainder=True)
    return train_dataset


# 加载训练数据集
data_path = "MNIST_Data/train"
train_dataset = create_dataset(data_path)

class MyLossMonitor(Callback):
    """
    Self defined loss monitor
    """
    def __init__(self, per_print_times=1):
        super(MyLossMonitor, self).__init__()
        self._per_print_times = per_print_times
        self._last_print_time = 0

        self.training_error_occured = False
        self.loss_thresh = 2.32

    def on_train_step_end(self, run_context):
        """
        Print training loss at the end of step.
        """
        cb_params = run_context.original_args()
        cur_epoch_num = cb_params.get("cur_epoch_num", 1)
        loss = float(np.mean(cb_params.net_outputs.asnumpy()))

        if isinstance(cb_params.initial_step, int):
            cur_step_in_epoch = (cb_params.initial_step + cb_params.cur_step_num - 1) % cb_params.batch_num + 1
        else:
            cur_step_in_epoch = (cb_params.cur_step_num - 1) % cb_params.batch_num + 1

        if isinstance(loss, float) and (np.isnan(loss) or np.isinf(loss)):
            raise ValueError("In epoch: {} step: {}, loss is NAN or INF, training process cannot continue, "
                             "terminating training.".format(cur_epoch_num, cur_step_in_epoch))

        # In disaster recovery scenario, the cb_params.cur_step_num may be rollback to previous step
        # and be less than self._last_print_time, so self._last_print_time need to be updated.
        if self._per_print_times != 0 and (cb_params.cur_step_num <= self._last_print_time):
            while cb_params.cur_step_num <= self._last_print_time:
                self._last_print_time -=\
                    max(self._per_print_times, cb_params.batch_num if cb_params.dataset_sink_mode else 1)

        if self._per_print_times != 0 and (cb_params.cur_step_num - self._last_print_time) >= self._per_print_times:
            self._last_print_time = cb_params.cur_step_num
            print("epoch: %s step: %s, loss is %s" % (cur_epoch_num, cur_step_in_epoch, loss), flush=True)
        
        if loss > self.loss_thresh and not self.training_error_occured:
            self.training_error_occured = True
            raise RuntimeError(f"TREError occurred, current loss {loss}, loss thresh is {self.loss_thresh}")

        # if cur_step_in_epoch == 23:
        if cur_step_in_epoch == 13:
            run_context.request_stop()


class LeNet5(nn.Cell):
    def __init__(self, num_class=10, num_channel=1):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode="valid")
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode="valid")
        self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
        self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
        self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()

    def construct(self, x):
        x = self.max_pool2d(self.relu(self.conv1(x)))
        x = self.max_pool2d(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


net = LeNet5()  # 模型初始化
loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")  # 损失函数
optim = nn.Momentum(net.trainable_params(), 0.01, 0.9)  # 优化器
model = Model(net, loss_fn=loss, optimizer=optim)  # Model封装

# 用户自定义保存的数据
append_info = ["epoch_num", "step_num", {"lr": 0.01, "momentum": 0.9}]
# 数据下沉模式下，默认保存最后一个step的Checkpoint文件
config_ck = CheckpointConfig(save_checkpoint_steps=10, format='safetensors', append_info=append_info)
# 保存的Checkpoint文件前缀是"lenet"，文件保存在"./lenet"路径下
ckpoint_cb = ModelCheckpoint(prefix='lenet', directory='./lenet', config=config_ck)

# 模拟程序故障，默认是在第6个epoch结束后故障
loss_cb = MyLossMonitor()
ckpt_path = "./lenet"

def ckpt_load_func():
    print(f'Begin to load checkpoint')
    ckpt_file = f"{ckpt_path}/lenet-1_10.safetensors"
    param_dict = ms.load_checkpoint(ckpt_file)
    print(f'End to load ckpt, param_dict.size={len(param_dict)}')
    # set resume traning epoch and step
    param_dict['epoch_num'] = ms.Parameter(ms.Tensor(1, ms.int32), name='epoch_num')
    param_dict['step_num'] = ms.Parameter(ms.Tensor(10, ms.int32), name='step_num')
    return param_dict, False

default_args = {
    "ckpt_load_fn": ckpt_load_func,
}
tft_cb = TrainFaultTolerance(ckpt_save_path=ckpt_path, ckpt_load_fn=ckpt_load_func)

# 数据下沉模式下，使用Model.train进行10个epoch的训练
# model.train(10, train_dataset, callbacks=[ckpoint_cb, my_callback, loss_cb], dataset_sink_mode=True)
model.train(1, train_dataset, callbacks=[ckpoint_cb, tft_cb, loss_cb], dataset_sink_mode=False)
