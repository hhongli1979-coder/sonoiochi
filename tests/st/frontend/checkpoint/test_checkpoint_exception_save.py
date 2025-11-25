



import os
from mindspore.train.model import Model
from mindspore import dataset as ds
from mindspore import log as logger
from mindspore.train.serialization import load_checkpoint
from mindspore.train.serialization import load_param_into_net
from mindspore.nn import Momentum
from mindspore.nn import SoftmaxCrossEntropyWithLogits
from mindspore.train.callback import CheckpointConfig
from mindspore.train.callback import ModelCheckpoint
from mindspore.train.callback import Callback
from mindspore.train.callback import LossMonitor
from tests.st.frontend.network_and_data.generator_fake_data import GeneratorFakeData
from tests.st.frontend.network_and_data.network import Conv2dReduceMean
from tests.st.frontend.utils.utils import find_newest_ckpt_file, find_ckpt_file


class EpochCallbackError(Callback):
    def __init__(self):
        super(EpochCallbackError, self).__init__()

    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        epoch_num = cb_params.cur_epoch_num
        if epoch_num % 3 == 0:
            raise RuntimeError("epoch error")

class ExceptionSaveFactory:
    def __init__(self, epoch_size=2, batch_size=32, num_classes=12):
        super().__init__()
        self.epoch_size = epoch_size
        self.batch_size = batch_size
        self.num_classes = num_classes

    def image_data_proc(self, size=256, batch_size=32, image_size=(3, 224, 224), num_classes=12):
        fake_dataset = GeneratorFakeData(size=size, batch_size=batch_size,
                                         image_size=image_size, num_classes=num_classes)
        dataset = ds.GeneratorDataset(fake_dataset, ["data", "label"])
        return dataset

    def me_train_with_dataset(self, net, callback_func, ckpt_path, data_volume="enough"):
        dataset = self.image_data_proc()
        loss = SoftmaxCrossEntropyWithLogits(sparse=False)
        opt = Momentum(learning_rate=0.1, momentum=0.9, params=net.get_parameters())
        model = Model(net, loss, opt)
        model.train(self.epoch_size, dataset, callbacks=callback_func, dataset_sink_mode=True)
        if os.listdir(ckpt_path) is []:
            logger.error("no ckpt file in {}".format(ckpt_path))
        else:
            newest_ckpt_file = find_newest_ckpt_file(ckpt_path)
            return load_checkpoint(newest_ckpt_file)

    def me_train_with_load_ckpt(self, net, callback_func, ckpt_file,
                                ckpt_path, data_volume="enough"):
        dataset = self.image_data_proc(data_volume)
        data_dict = load_checkpoint(ckpt_file_name=ckpt_file, net=net)
        loss = SoftmaxCrossEntropyWithLogits(sparse=False)
        opt = Momentum(learning_rate=0.1, momentum=0.9, params=net.get_parameters())
        load_param_into_net(net, data_dict)
        load_param_into_net(opt, data_dict)
        model = Model(net, loss, opt)
        model.train(1, dataset, callbacks=[callback_func, LossMonitor()], dataset_sink_mode=True)
        newest_ckpt_file = find_newest_ckpt_file(ckpt_path)
        return load_checkpoint(newest_ckpt_file)

def test_checkpoint_exception_save_true_train_error_new_path():
    fact = ExceptionSaveFactory(epoch_size=5, batch_size=32)
    net = Conv2dReduceMean()
    config = CheckpointConfig(exception_save=True)
    cur_dir = os.getcwd()
    ckpoint_cb = ModelCheckpoint(prefix="CKPT_info", directory=cur_dir, config=config)
    epoch_cb = EpochCallbackError()
    try:
        fact.me_train_with_dataset(net, callback_func=[ckpoint_cb, epoch_cb], ckpt_path=cur_dir)
    except Exception as e:
        logger.error("------------error msg: {}-------------".format(e))
    file_name = find_ckpt_file(cur_dir)
    assert "CKPT_info-3_8_breakpoint" in file_name
    assert "CKPT_info_1-3_8_breakpoint" not in file_name
