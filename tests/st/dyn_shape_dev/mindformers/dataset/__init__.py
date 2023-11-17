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
"""MindFormers Dataset."""
from .mask import SimMask, MaeMask
from .transforms import Mixup, rand_augment_transform, auto_augment_transform, augment_and_mix_transform, RandomErasing, \
    RandomChoiceTokenizerForward, TokenizerForward, TokenizeWithLabel, LabelPadding, \
    CaptionTransform, BatchResize, BCHW2BHWC, BatchPILize, BatchNormalize, BatchCenterCrop, BatchToTensor, \
    RandomCropDecodeResize, RandomResizedCrop, Resize, RandomHorizontalFlip
from .build_dataset import build_dataset
from .dataloader.build_dataloader import build_dataset_loader
from .mask.build_mask import build_mask
from .sampler.build_sampler import build_sampler
from .transforms.build_transforms import build_transforms
from .base_dataset import BaseDataset
from .causal_language_model_dataset import CausalLanguageModelDataset
from .utils import check_dataset_config

__all__ = ['BaseDataset', 'CausalLanguageModelDataset', 'check_dataset_config']

__all__.extend(mask.__all__)
__all__.extend(transforms.__all__)
