import numpy as np
import argparse

from mindspore import nn, Tensor
import mindspore as ms
import mindspore.log as logger
import mindspore
from mindspore.profiler import ProfilerLevel, ProfilerActivity, AicoreMetrics, ExportType
from mindspore.profiler.profiler import analyse
from mindspore.profiler import mstx, tensorboard_trace_handler


class ReluNet(nn.Cell):
    '''单算子动态shape网络'''

    def __init__(self):
        """init"""
        super(ReluNet, self).__init__()
        self.relu = nn.ReLU()

    def construct(self, x):
        """construct"""
        x = self.relu(x)
        return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MindSpore Example for dynamic shape relu net')
    parser.add_argument("--output_path", type=str, default="./profiler_output")
    args = parser.parse_args()

    experimental_config = mindspore.profiler._ExperimentalConfig(profiler_level=ProfilerLevel.Level2, aic_metrics=AicoreMetrics.PipeUtilization, l2_cache=True, mstx=False, data_simplification=False, export_type=[ExportType.Text], mstx_domain_include=[], mstx_domain_exclude=[])
    
    profiler = mindspore.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU], with_stack=True, profile_memory=True, data_process=True, parallel_strategy=True, hbm_ddr=True, pcie=True, on_trace_ready=mindspore.profiler.tensorboard_trace_handler(dir_name=args.output_path, worker_name="profs", analyse_flag=False, async_mode=False), experimental_config=experimental_config)
    
    net = ReluNet()
    input_dyn = Tensor(shape=[3, None], dtype=ms.float32)
    net.set_inputs(input_dyn)
    input1 = Tensor(np.random.random([3, 10]), dtype=ms.float32)
    profiler.start()
    output = net(input1)
    profiler.stop()
    analyse(profiler_path=args.output_path)
    logger.info(output)
