# Copyright 2022 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""MindFormers Core."""
from .lr import build_lr
from .loss import build_loss
from .optim import build_optim
from .callback import build_callback
from .lr import LearningRateWiseLayer, WarmUpDecayLR, ConstantWarmUpLR, LinearWithWarmUpLR, CosineWithWarmUpLR, \
    CosineWithRestartsAndWarmUpLR, PolynomialWithWarmUpLR
from .loss import SoftTargetCrossEntropy, MSELoss, L1Loss, CrossEntropyLoss, CompareLoss
from .optim import FusedAdamWeightDecay, FP32StateAdamWeightDecay
from .callback import ObsMonitor, MFLossMonitor, CheckpointMointor, SummaryMonitor, ProfileMonitor, EvalCallBack
from .context import build_context, build_profile_cb, init_context
from .clip_grad import ClipGradNorm
from .parallel_config import build_parallel_config

__all__ = ['build_parallel_config', 'ClipGradNorm']
__all__.extend(lr.__all__)
__all__.extend(loss.__all__)
__all__.extend(optim.__all__)
__all__.extend(callback.__all__)
__all__.extend(context.__all__)
