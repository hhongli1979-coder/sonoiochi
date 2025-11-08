import os
import tempfile

import mindspore as ms
from mindspore import context
from mindspore.profiler import ProfilerLevel, AicoreMetrics

from profiler_check import MSProfilerChecker
from model_zoo import TinyTransformer
from fake_dataset import FakeDataset


def collect_profiler_data(tmpdir):
    """
    Collect profiler data.
    """
    experimental_config = ms.profiler._ExperimentalConfig(
        profiler_level=ProfilerLevel.Level2,
        aic_metrics=AicoreMetrics.MemoryAccess,
    )
    schedule = ms.profiler.schedule(wait=0, warmup=0, active=4, repeat=1, skip_first=0)
    profile = ms.profiler.profile(schedule=schedule, on_trace_ready=ms.profiler.tensorboard_trace_handler(dir_name=tmpdir), experimental_config=experimental_config)
    net = TinyTransformer(d_model=2, nhead=1, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=4)
    nlp_dataset = FakeDataset.create_fake_nlp_dataset(seq_len=1, batch_size=1, d_model=2, tgt_len=1, num_samples=4)
    profile.start()
    for src, tgt in nlp_dataset:
        net(src, tgt)
        profile.step()
    profile.stop()


def test_func_profiler_resnet50_aic_metrics_memory_access_l2():
    with tempfile.TemporaryDirectory() as tmpdir:
        context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
        context.set_context(jit_level="O0")
        collect_profiler_data(tmpdir)
        prof_config = {"output_path": tmpdir, "pynative_step": True}
        prof_check = MSProfilerChecker(prof_config, 1, check_step_id=[0, 1, 2, 3])
        prof_check()
