from transformer.pangu_modeling import PanGUForGeneration, PanGUConfig, PanguAlphaTrainOneStepWithLossScaleCell
from transformer.transformer import ParallelConfig, set_parallel_env
from transformer.args import get_args
from transformer.dataset import ToyDataset
from transformer.utils import filter_weight_decay_params, LearningRate, LossCallBack
from transformer.tokenizer import Tokenzier
from mindspore import nn
from mindspore.train.callback import TimeMonitor
from mindspore.train.model import Model


def main():
    args = get_args()

    ParallelConfig.set_global_parallel_config(dp=1, mp=1)
    set_parallel_env(config=ParallelConfig)

    pangu_config = PanGUConfig()
    pangu_config.eos_token = 6
    pangu_config.parallel_config = ParallelConfig
    pangu_config.encoder_layers = 3
    pangu = PanGUForGeneration(pangu_config)

    tokenizer = Tokenzier()
    task = ToyDataset(file_path='/home/mark/下载/dev-v2.0.json',
                      tokenizer=tokenizer,
                      seq_length=64)
    ds = task.get_dataset()
    ds = ds.batch(args.batch_size)

    params = filter_weight_decay_params(pangu.trainable_params(), weight_decay=0.1)

    lr = LearningRate(learning_rate=1e-4, end_learning_rate=1e-6,
                      warmup_steps=1000,
                      decay_steps=200000)

    optimizer = nn.AdamWeightDecay(params, learning_rate=lr, eps=1e-8, beta1=0.9, beta2=0.95)

    callback_size = 2

    callback = [
        TimeMonitor(callback_size),
        LossCallBack(callback_size, 0)
    ]

    net_with_cell_wrapper = PanguAlphaTrainOneStepWithLossScaleCell(network=pangu,
                                                                    optimizer=optimizer)

    model = Model(net_with_cell_wrapper)
    model.train(1, ds, callbacks=callback, sink_size=callback_size, dataset_sink_mode=True)


if __name__ == '__main__':
    main()
