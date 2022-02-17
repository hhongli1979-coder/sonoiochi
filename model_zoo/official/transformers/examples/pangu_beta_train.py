from transformer.pangu_beta_modeling import PanGUBetaForGeneration, PanGUBetaConfig, \
    PanguBetaTrainOneStepWithLossScaleCell
from transformer.transformer import ParallelConfig, set_parallel_env
from transformer.args import get_args
from transformer.dataset import ToyDataset
from transformer.utils import filter_weight_decay_params, LearningRate, LossCallBack
from transformer.tokenizer import Tokenzier
from mindspore import nn
from mindspore.train.callback import TimeMonitor
from mindspore.train.model import Model
from mindspore.nn.wrap.cell_wrapper import _VirtualDatasetCell
import logging


def main():
    args = get_args()
    device_num = args.device_num
    ParallelConfig.set_global_parallel_config(dp=1, mp=8, recompute=False, stages=2)
    set_parallel_env(config=ParallelConfig)

    pangu_config = PanGUBetaConfig(encoder_num_layers=1,
                                   decoder_num_layers=1,
                                   src_seq_length=64,
                                   tgt_seq_length=10,
                                   batch_size=args.batch_size,
                                   hidden_size=256,
                                   num_heads=16,
                                   ffn_hidden_size=1024,
                                   eos_token=6,
                                   parallel_config=ParallelConfig)

    pangu = PanGUBetaForGeneration(pangu_config)
    pangu = _VirtualDatasetCell(pangu)
    logging.info(f"Config:{pangu_config}")
    tokenizer = Tokenzier()
    task = ToyDataset(file_path=args.data_url,
                      tokenizer=tokenizer,
                      seq_length=(pangu_config.src_seq_length, pangu_config.src_seq_length))
    ds = task.get_dataset()
    ds = ds.batch(int(args.batch_size / device_num))

    if ParallelConfig.pipeline_stage > 1:
        params = pangu.infer_param_pipeline_stage()
    else:
        params = pangu.trainable_params()
    params = filter_weight_decay_params(params, weight_decay=0.1)

    lr = LearningRate(learning_rate=1e-4, end_learning_rate=1e-6,
                      warmup_steps=1000,
                      decay_steps=200000)

    optimizer = nn.AdamWeightDecay(params, learning_rate=lr, eps=1e-8, beta1=0.9, beta2=0.95)

    callback_size = 2

    callback = [
        TimeMonitor(callback_size),
        LossCallBack(callback_size, 0)
    ]

    net_with_cell_wrapper = PanguBetaTrainOneStepWithLossScaleCell(network=pangu,
                                                                   optimizer=optimizer,
                                                                   config=pangu_config)

    model = Model(net_with_cell_wrapper)
    model.train(int(ds.get_dataset_size() / callback_size), ds, callbacks=callback, sink_size=callback_size,
                dataset_sink_mode=True)


if __name__ == '__main__':
    main()
