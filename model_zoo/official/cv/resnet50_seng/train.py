import numpy as np
import mindspore as ms
# pylint: disable=unused-import
import mindspore.profiler

# from resnet import resnet50
from resnet_seng import resnet50
from model_seng import Model_SENG
from lr_generator import get_lr
from seng import SENG_GPU
from checkpoint_seng import CheckPointSENG
from utils import create_cifar10_dataset, create_ilsvrc2012_dataset, get_seng_parser, next_profiler_dir, preprocess_args, SmoothCrossEntropy
from step_time_monitor import StepTimeMonitor

def get_model_damping(opts, total_epochs, steps_per_epoch):
    damping_each_step = []
    total_epochs = int(total_epochs)
    total_steps = steps_per_epoch * total_epochs
    for i in range(total_steps):
        tmp0 = (i + 1) / steps_per_epoch
        damping_local = opts.damping_init * (opts.damping_decay**(tmp0 / 10))
        damping_each_step.append(damping_local)
    damping_each_step = np.array(damping_each_step).astype(np.float32)
    return damping_each_step

ms.common.set_seed(1)

if __name__ == '__main__':
    args = get_seng_parser().parse_args()
    preprocess_args(args)

    save_graphs = (args.debug & 1 != 0)
    do_profile = (args.debug & 2 != 0)
    enable_graph_kernel = (args.debug & 4 == 0)

    ms.context.set_context(mode=ms.context.GRAPH_MODE, device_target=args.device_target,
                           save_graphs=save_graphs, max_call_depth=10000,
                           enable_graph_kernel=enable_graph_kernel)

    if do_profile:
        profiler = ms.profiler.Profiler(output_path=next_profiler_dir('seng'))

    if args.device_num > 1:
        ms.communication.management.init()
        ms.context.set_auto_parallel_context(device_num=args.device_num,
                                             parallel_mode=ms.context.ParallelMode.DATA_PARALLEL,
                                             gradients_mean=True)
        rank = ms.communication.management.get_rank()
        # prevent different process from writing on the same ckpt
        args.ckpt_save_path = args.ckpt_save_path + "_" + str(rank) + "/"
    else:
        rank = 0

    image_size = args.image_size
    if args.dataset == "cifar10":
        ds_train = create_cifar10_dataset(args.data_path, 'train',
                                          batch_size=args.batch_size, image_size=image_size, repeat_size=1)
    else:
        ds_train = create_ilsvrc2012_dataset(args.data_path, 'train', batch_size=args.batch_size,
                                             image_size=image_size, repeat_size=1,
                                             world_size=args.device_num, rank=rank)
    len_ds_train = ds_train.get_dataset_size()
    lr = get_lr(lr_init=args.lr_init, lr_end=args.lr_end, lr_max=args.lr_max, warmup_epochs=args.warmup_epoch,
                total_epochs=args.epoch_size, steps_per_epoch=len_ds_train,
                lr_decay_mode=args.lr_decay_mode, decay_epochs=args.decay_epochs)
    damping = get_model_damping(args, total_epochs=args.epoch_size, steps_per_epoch=len_ds_train)

    net = resnet50(args.class_num, damping=damping, input_hw=(image_size, image_size), extra_args=args)

    all_parameters = tuple(net.get_parameters())
    opt = SENG_GPU(net.trainable_params(), ms.Tensor(lr), args.momentum, all_parameters, damping, args.loss_scale, args)

    # loss = ms.nn.loss.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    loss = SmoothCrossEntropy(args.label_smoothing, args.class_num)
    loss_scale = ms.train.loss_scale_manager.FixedLossScaleManager(args.loss_scale, drop_overflow_update=False)
    model_args = {"loss_fn": loss, "optimizer": opt, "loss_scale_manager": loss_scale,
                  "metrics": {'acc1': ms.nn.metrics.Accuracy()}, "amp_level": "O2", "keep_batchnorm_fp32": False}
    if args.frequency == 1:
        # This part enables debugging with single graph.
        model = ms.train.Model(net, **model_args)
    else:
        model = Model_SENG(net, frequency=args.frequency, **model_args)

    if args.verbose >= 1:
        callbacks = [ms.train.callback.LossMonitor(), StepTimeMonitor()]
    else:
        callbacks = [ms.train.callback.TimeMonitor()]

    if args.save_ckpt:
        config_ck = ms.train.callback.CheckpointConfig(save_checkpoint_steps=len_ds_train,
                                                       keep_checkpoint_max=args.epoch_size)
        ckpoint_cb = CheckPointSENG(prefix="checkpoint_seng",
                                    config=config_ck, directory=args.ckpt_save_path)
        callbacks.append(ckpoint_cb)

    # dataset_sink_mode must be True here, otherwise ./dataset_helper.py will raise Error
    model.train(args.epoch_size, ds_train, callbacks=callbacks, dataset_sink_mode=True)
    if do_profile:
        profiler.analyse()
