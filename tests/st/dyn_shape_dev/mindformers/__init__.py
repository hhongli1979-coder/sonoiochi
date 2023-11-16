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

"""mindformers init"""
from mindformers import core, auto_class, dataset, models, modules, wrapper, tools
from mindformers.pipeline import pipeline, BasePipeline
from mindformers.trainer import BaseTrainer, Trainer, TrainingArguments, BaseArgsConfig, RunnerConfig, DatasetConfig, \
    DataLoaderConfig, ConfigArguments, ContextConfig, \
    CloudConfig, CheckpointConfig, ParallelContextConfig, OptimizerConfig, LRConfig, WrapperConfig, \
    CausalLanguageModelingTrainer
from mindformers.core import build_parallel_config, ClipGradNorm, LearningRateWiseLayer, WarmUpDecayLR, \
    ConstantWarmUpLR, LinearWithWarmUpLR, CosineWithWarmUpLR, \
    CosineWithRestartsAndWarmUpLR, PolynomialWithWarmUpLR, SoftTargetCrossEntropy, MSELoss, L1Loss, CrossEntropyLoss, \
    CompareLoss, FusedAdamWeightDecay, FP32StateAdamWeightDecay, ObsMonitor, MFLossMonitor, CheckpointMointor, \
    SummaryMonitor, ProfileMonitor, EvalCallBack, build_context, build_profile_cb, init_context
from mindformers.dataset import BaseDataset, CausalLanguageModelDataset, check_dataset_config, SimMask, MaeMask, Mixup, \
    rand_augment_transform, auto_augment_transform, augment_and_mix_transform, RandomErasing, \
    RandomChoiceTokenizerForward, TokenizerForward, TokenizeWithLabel, LabelPadding, \
    CaptionTransform, BatchResize, BCHW2BHWC, BatchPILize, BatchNormalize, BatchCenterCrop, BatchToTensor, \
    RandomCropDecodeResize, RandomResizedCrop, Resize, RandomHorizontalFlip
from mindformers.models import BaseConfig, BaseModel, BaseProcessor, BaseImageProcessor, BaseAudioProcessor
from mindformers.modules import AttentionMask, VocabEmbedding, MultiHeadAttention, \
    FeedForward, TransformerEncoder, TransformerDecoder, TransformerEncoderLayer, TransformerDecoderLayer, \
    Transformer, TransformerOpParallelConfig, EmbeddingOpParallelConfig, TransformerRecomputeConfig, MoEConfig, \
    OpParallelConfig, FixedSparseAttention, Dropout, LayerNorm, Linear, LocalBlockSparseAttention
from mindformers.wrapper import MFTrainOneStepCell, MFPipelineWithLossScaleCell, build_wrapper
from mindformers.tools import logger, cloud_monitor, Local2ObsMonitor, Obs2Local, mox_adapter, MindFormerRegister, \
    MindFormerModuleType, ActionDict, MindFormerConfig
from mindformers.auto_class import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer
from .mindformer_book import MindFormerBook

__all__ = []
__all__.extend(dataset.__all__)
__all__.extend(models.__all__)
__all__.extend(core.__all__)
__all__.extend(tools.__all__)
__all__.extend(auto_class.__all__)
