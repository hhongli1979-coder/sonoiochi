import json
import argparse
from mindspore.profiler import ProfilerLevel, ProfilerActivity, AicoreMetrics, ExportType
import mindspore.profiler as Prof
from mindspore.profiler import HostSystem
from mindspore.profiler import mstx, tensorboard_trace_handler
from mindspore.profiler import mstx
from mindspore.profiler.profiler import analyse

from model_zoo import create_resnet50
import mindspore
import mindspore.dataset as ds
import mindspore.runtime as rt
from mindspore.nn.optim.momentum import Momentum
from mindspore import nn, ops
from mindspore.communication import init

rt.set_memory(max_size="28GB")
# mindspore.set_context(mode=mindspore.GRAPH_MODE)
# mindspore.set_auto_parallel_context(parallel_mode=mindspore.ParallelMode.DATA_PARALLEL)
# init()

class Config:
    run_distribute = True
    parameter_server = False
    dataset_sink_mode_train = False
    sink_size_train = -1

    # Path for local
    output_dir = "../outputs"
    checkpoint_path = "./checkpoint/"

    # train相关
    optimizer = "Momentum"
    class_num = 10
    batch_size = 32
    loss_scale = 1024
    momentum = 0.9
    weight_decay = 0.0001
    epoch_size = 5
    start_epoch = 0
    resume_ckpt = ""
    save_checkpoint = False
    save_checkpoint_epochs = 5
    keep_checkpoint_max = 10
    save_checkpoint_path = "./resnet_ckpt"
    warmup_epochs = 5
    lr_decay_mode = "poly"
    lr_init = 0.01
    lr_end = 0.00001
    lr_max = 0.1
    lars_epsilon = 0.0
    lars_coefficient = 0.001
    pretrain_epoch_size = 0
    net_name = "resnet50"
    dataset = "cifar10"

    pre_trained = None
    run_eval = False
    eval_dataset_path = ""
    filter_weight = False
    save_best_ckpt = True
    eval_start_epoch = 40
    eval_interval = 1
    enable_cache = False
    cache_session_id = ""
    boost_mode = "O0"
    conv_init = "XavierUniform"
    dense_init = "TruncatedNormal"
    all_reduce_fusion_config = [85, 160]
    train_image_size = 224
    eval_image_size = 224
    train_image_num = 32
    eval_image_num = 32
    num_samples = 320

    # summary相关
    summary_collect_train = False
    collect_freq = 10
    collect_specified_data = None
    keep_default_action = True
    custom_lineage_data = None
    collect_tensor_freq = None
    max_file_size = None
    export_options = None
    summary_dir_train = "./summaries/resnet_train"

    # profiler相关
    profiler = False
    # profiler
    start_step = 1
    end_step = 10
    profiler_dir = "./profiler_output"
    profiler_level = ProfilerLevel.Level1
    activities = [ProfilerActivity.CPU, ProfilerActivity.NPU]
    aicore_metrics = AicoreMetrics.L2Cache
    with_stack = True
    profile_memory = True
    data_process = False
    parallel_strategy = False
    start_profile = True
    l2_cache = False
    hbm_ddr = True
    sys_interconnection = False
    sys_io = False
    pcie = False
    sync_enable = True
    data_simplification = True
    mstx = False
    dynamic_profiler = False
    add_metadata = False
    analyse_flag = True
    async_mode = True
    mstx_domain_exclude = []
    mstx_domain_include = []
    record_shapes = False
    host_sys = [HostSystem.CPU]
    wait = 0
    warmup = 0
    active = 1
    repeat = 1
    skip_first = 0
    dir_name = "./data_prof"
    worker_name = ""
    export_type = [ExportType.Text, ExportType.Db]
    cfg_paths = "./"


    # dump相关
    reserve_class_name_in_scope = True

    #dynamic dump
    dynamic_step_dump = False
    start_step_dump = 1
    start_end_dump = 3

    # 保存ir图
    save_graphs = False
    save_graphs_path = "./graphs"

    enable_tensordump_step = False
    steps = [2]

    # apidump相关
    enable_api_dump = False
    api_dump_start_epoch = start_epoch
    api_dump_stop_epoch = epoch_size - start_epoch
    api_dump_output_path = "./ts_api_dump"
    retain_backward = False
    compare_statedict = False
    api_dump_mode = "all"
    scope = []
    dump_type = "all"
    filter_data = True
    filter_stack = True
    api_dump_overflow = False
    statistic_category = ['max', 'min', 'avg']

    #stress_detect
    stress_detect_epoch = False
    stress_detect_step = False




def create_dataset(data_dir, batch_size=32, train_image_size=224):
    data_set = ds.Cifar10Dataset(data_dir, shuffle=True)
    trans = []
    trans += [
        ds.vision.Resize((train_image_size, train_image_size)),
        ds.vision.Rescale(1.0 / 255.0, 0.0),
        ds.vision.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
        ds.vision.HWC2CHW()
    ]
    type_cast_op = ds.transforms.transforms.TypeCast(mindspore.int32)
    data_set = data_set.map(operations=type_cast_op, input_columns="label", num_parallel_workers=8)
    data_set = data_set.map(operations=trans, input_columns="image", num_parallel_workers=8)
    data_set = data_set.batch(batch_size, drop_remainder=True)
    return data_set


def train_process(data_dir):
    cfg  = Config()
    schedule = mindspore.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0)
    experimental_config = mindspore.profiler._ExperimentalConfig(profiler_level=cfg.profiler_level, aic_metrics=cfg.aicore_metrics,
                        l2_cache=cfg.l2_cache, mstx=cfg.mstx, data_simplification=cfg.data_simplification, export_type=cfg.export_type,
                        sys_io=cfg.sys_io, sys_interconnection=cfg.sys_interconnection, mstx_domain_include=cfg.mstx_domain_include, mstx_domain_exclude=cfg.mstx_domain_exclude, host_sys=cfg.host_sys)

    prof =  mindspore.profiler.profile(activities=cfg.activities, with_stack=cfg.with_stack, profile_memory=cfg.profile_memory, data_process=cfg.data_process,
                                       parallel_strategy=cfg.parallel_strategy, hbm_ddr=cfg.hbm_ddr, pcie=cfg.pcie, on_trace_ready=mindspore.profiler.tensorboard_trace_handler(dir_name=cfg.dir_name, 
                                       analyse_flag=cfg.analyse_flag, async_mode=cfg.async_mode), schedule=schedule, record_shapes=cfg.record_shapes, experimental_config=experimental_config)
    if cfg.add_metadata:
        data = {"world_size": 2, "sequence_parallel": False, "hooks": "dajl"}
        prof.add_metadata("gsfa", "13")
        prof.add_metadata("q3123", "12%")
        prof.add_metadata_json("distribute_args", json.dumps(data))
    prof.start() 
    net = create_resnet50()
    dataset = create_dataset(data_dir)

    optim = Momentum(net.get_parameters(), 0.01, 0.9)
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    # grad_reducer = nn.DistributedGradReducer(optim.parameters, True)

    def forward_fn(data, label):
        tl_id = mstx.range_start('Forward', None, domain="first_domain")
        out = net(data)
        loss_value = loss_fn(out, label)
        mstx.range_end(tl_id, domain="first_domain")
        return loss_value, out

    grad_fn = ops.value_and_grad(forward_fn, None, optim.parameters, has_aux=True)
    
    def train_step(data, label):
        tl_id2 = mstx.range_start('Backward', None, domain="first2_domain")
        (loss, _), grads = grad_fn(data, label)
        mstx.range_end(tl_id2, domain="first2_domain")
        # grads = grad_reducer(grads)
        optim(grads)
        return loss
    
    size = dataset.get_dataset_size()
    net.set_train()

    for batch, (data, label) in enumerate(dataset.create_tuple_iterator()):
        loss = train_step(data, label)
        if batch % 100 == 0:
            loss, current = loss.asnumpy(), batch
            print(f"loss: {loss:>7f}  [{current:>3d}/{size:>3d}]")
        prof.step()
        if batch == 10:
            break
    prof.stop()
    analyse(profiler_path=cfg.dir_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ResNet with Cluster Pipeline Parallel")
    parser.add_argument("--data_dir", type=str, help="Path to the Cifar10 dataset directory")
    args = parser.parse_args()
    train_process(args.data_dir)
