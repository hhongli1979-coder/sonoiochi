import argparse

import mindspore
import numpy as np
from mindspore import log as logger
from mindspore import nn, Tensor
import mindspore.ops as ops
from mindspore.profiler import ProfilerLevel, ProfilerActivity, AicoreMetrics, ExportType
from mindspore.profiler.profiler import analyse
from mindspore.profiler import mstx, tensorboard_trace_handler


class AdaptiveAvgPool3DNet(nn.Cell):
    """init net"""
    def __init__(self, output_size):
        super(AdaptiveAvgPool3DNet, self).__init__()
        self.output_size_ = output_size
        self.adaptive_avg_pool_3d = ops.AdaptiveAvgPool3D(self.output_size_)

    def construct(self, x_):
        """construct"""
        return self.adaptive_avg_pool_3d(x_)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MindSpore Example for adaptive_avg_pool_3d')
    parser.add_argument("--output_path", type=str, default="./profiler_output")
    args = parser.parse_args()
    experimental_config = mindspore.profiler._ExperimentalConfig(profiler_level=ProfilerLevel.Level2, aic_metrics=AicoreMetrics.PipeUtilization, l2_cache=True, mstx=False, data_simplification=False, export_type=[ExportType.Text], mstx_domain_include=[], mstx_domain_exclude=[])

    profiler = mindspore.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU], with_stack=True, profile_memory=True, data_process=True, parallel_strategy=True, hbm_ddr=True, pcie=True, on_trace_ready=mindspore.profiler.tensorboard_trace_handler(dir_name=args.output_path, worker_name="profs", analyse_flag=False, async_mode=False), experimental_config=experimental_config)

    input_x_val = np.zeros((1, 1, 2, 2, 2))
    input_x_val[:, :, 0, :, :] += 1
    input_x = Tensor(input_x_val, mindspore.float32)
    adaptive_avg_pool_3d = ops.AdaptiveAvgPool3D(output_size=(1, 1, 1))

    profiler.start()
    output = adaptive_avg_pool_3d(input_x)

    profiler.stop()
    analyse(profiler_path=args.output_path)
    
    logger.info(output)