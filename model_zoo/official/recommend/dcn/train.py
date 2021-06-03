import os
from mindspore import Model, context
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, TimeMonitor
from src.deep_and_cross import PredictWithSigmoid, TrainStepWrap, NetWithLossClass, DeepCrossModel
from src.callbacks import LossCallBack
from src.datasets import create_dataset, DataType
from src.config import DeepCrossConfig
from mindspore.communication.management import init, get_group_size
from mindspore.context import ParallelMode

def get_DCN_net(configure):
    """
    Get network of deep&cross model.
    """
    DCN_net = DeepCrossModel(configure)

    loss_net = NetWithLossClass(DCN_net)
    train_net = TrainStepWrap(loss_net)
    eval_net = PredictWithSigmoid(DCN_net)

    return train_net, eval_net

class ModelBuilder():
    """
    Build the model.
    """
    def __init__(self):
        pass

    def get_hook(self):
        pass

    def get_train_hook(self):
        hooks = []
        callback = LossCallBack()
        hooks.append(callback)
        if int(os.getenv('DEVICE_ID')) == 0:
            pass
        return hooks

    def get_net(self, configure):
        return get_DCN_net(configure)

def test_train(configure):
    """
    test_train
    """
    if configure.is_distributed:
        if configure.device_target == "Ascend":
            context.set_context(device_id=configure.device_id, device_target=configure.device_target)
            init()
        elif configure.device_target == "GPU":
            context.set_context(device_target=configure.device_target)
            init()

        configure.group_size = get_group_size()
        device_num = configure.group_size
        context.reset_auto_parallel_context()
        context.set_auto_parallel_context(device_num=device_num, parallel_mode=ParallelMode.DATA_PARALLEL,
                                          gradients_mean=True)
    else:
        context.set_context(device_target=configure.device_target, device_id=configure.device_id)

    data_path = configure.data_path
    batch_size = configure.batch_size
    field_size = configure.field_size
    target_column = field_size + 1
    print("field_size: {} ".format(field_size))
    epochs = configure.epochs
    if configure.dataset_type == "tfrecord":
        dataset_type = DataType.TFRECORD
    elif configure.dataset_type == "mindrecord":
        dataset_type = DataType.MINDRECORD
    else:
        dataset_type = DataType.H5
    ds_train = create_dataset(data_path, train_mode=True, epochs=1,
                              batch_size=batch_size, data_type=dataset_type, target_column=target_column)
    print("ds_train.size: {}".format(ds_train.get_dataset_size()))
    net_builder = ModelBuilder()
    train_net, _ = net_builder.get_net(configure)
    train_net.set_train()
    model = Model(train_net)
    
    #dcn = DeepCrossModel(configure)
    #for item in ds_train.create_dict_iterator():
    #    print(type(item['feat_ids']))
    #    print(type(item['feat_vals']))
    #    print(type(item['label']))
    #    loss =  train_net.construct(item['feat_ids'], item['feat_vals'], item['label'])
    #    print(loss)
    #    exit()
    
    callback = LossCallBack(config=configure)
    ckptconfig = CheckpointConfig(save_checkpoint_steps=ds_train.get_dataset_size(),
                                  keep_checkpoint_max=10)
    ckpoint_cb = ModelCheckpoint(prefix='deepcross_train', directory=configure.ckpt_path, config=ckptconfig)
    model.train(epochs, ds_train, callbacks=[TimeMonitor(ds_train.get_dataset_size()), callback, ckpoint_cb])



if __name__ == "__main__":
    config = DeepCrossConfig()
    config.argparse_init()
    test_train(config)

