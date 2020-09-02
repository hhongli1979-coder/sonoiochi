/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "utils/flags.h"
namespace mindspore {
// flag names
const char GRAPH_FLAG_MIX_PRECISION_FP16[] = "fp16";
const char GRAPH_FLAG_MIX_PRECISION_FP32[] = "fp32";

const char GRAPH_FLAG_HAS_EFFECT[] = "has_effect";

// useless
const char GRAPH_FLAG_HAS_IO_EFFECT[] = "has_io_effect";
const char GRAPH_FLAG_HAS_MEM_EFFECT[] = "has_mem_effect";

const char GRAPH_FLAG_EFFECT_PATIAL_ORDER[] = "_effect_partial_order";
const char GRAPH_FLAG_RANDOM_EFFECT[] = "_random_effect";
const char GRAPH_FLAG_SIDE_EFFECT[] = "_side_effect";

const char kPrimHasIOEffect[] = "_io_side_effect_flag";
const char kPrimHasMemEffect[] = "_mem_side_effect_flag";
const char kPrimEffectExpired[] = "_side_effect_expired_flag";

// use once
const char kDependHasIOEffect[] = "_depend_io_side_effect_flag";
const char kDependHasMemEffect[] = "_depend_mem_side_effect_flag";
}  // namespace mindspore
