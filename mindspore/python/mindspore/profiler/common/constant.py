# Copyright 2020-2024 Huawei Technologies Co., Ltd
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
"""Constant values"""
from enum import Enum


class DeviceTarget(Enum):
    """The device target enum."""

    CPU = "CPU"
    GPU = "GPU"
    ASCEND = "Ascend"


class ProfilerLevel(Enum):
    """The profiler level enum."""

    LevelNone = "LevelNone"
    Level0 = "Level0"
    Level1 = "Level1"
    Level2 = "Level2"


class ProfilerActivity(Enum):
    """The profiler activity enum."""

    NPU = "NPU"
    GPU = "GPU"
    CPU = "CPU"


class AicoreMetrics(Enum):
    """The aicore metrics enum."""

    PipeUtilization = "PipeUtilization"
    ArithmeticUtilization = "ArithmeticUtilization"
    Memory = "Memory"
    MemoryL0 = "MemoryL0"
    MemoryUB = "MemoryUB"
    ResourceConflictRatio = "ResourceConflictRatio"
    L2Cache = "L2Cache"
    AiCoreNone = "None"


class TimelineLayer(Enum):
    """Timeline layer types."""

    MINDSPORE = "MindSpore"
    CPU_OP = "CPU OP"
    CANN = "CANN"
    SCOPER_LAYER = "Scope Layer"
    ASCEND_HARDWARE = "Ascend Hardware"
    AI_CORE_FREQ = "AI Core Freq"
    HBM = "HBM"
    PCLE = "PCle"
    HCCS = "HCCS"
    LLC = "LLC"
    NPU_MEM = "NPU MEM"
    STARS_SOC_INFO = "Stars Soc Info"
    STARS_Chip_Trans = "Stars Chip Trans"
    ACC_PMU = "Acc PMU"
    SIO = "SIO"
    QOS = "QoS"
    OVERLAP_ANALYSIS = "Overlap Analysis"


class OverlapAnalysisTidName(Enum):
    """Overlap analysis tid name in timeline."""

    COMPUTING = "Computing"
    COMMUNICATION = "Communication"
    COMMUNICATION_NOT_OVERLAP = "Communication(Not Overlapped)"
    FREE = "Free"


class OpSummaryHeaders(Enum):
    """Op summary csv headers."""

    STEP_ID = "Step ID"
    DEVICE_ID = "Device_id"
    MODEL_NAME = "Model Name"
    MODEL_ID = "Model ID"
    TASK_ID = "Task ID"
    STREAM_ID = "Stream ID"
    OP_NAME = "Op Name"
    OP_TYPE = "OP Type"
    TASK_TYPE = "Task Type"
    TASK_START_TIME = "Task Start Time(us)"
    TASK_DURATION = "Task Duration(us)"
    TASK_WAIT_TIME = "Task Wait Time(us)"
    BLOCK_DIM = "Block Dim"
    MIX_BLOCK_DIM = "Mix Block Dim"
    INPUT_SHAPES = "Input Shapes"
    INPUT_DATA_TYPES = "Input Data Types"
    INPUT_FORMATS = "Input Formats"
    OUTPUT_SHAPES = "Output Shapes"
    OUTPUT_DATA_TYPES = "Output Data Types"
    OUTPUT_FORMATS = "Output Formats"
