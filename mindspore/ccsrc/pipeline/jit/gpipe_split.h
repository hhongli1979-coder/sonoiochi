/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_GPIPE_SPLIT_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_GPIPE_SPLIT_H_

#include <unordered_map>
#include <vector>
#include "base/base.h"
#include "ir/manager.h"
#include "pipeline/jit/resource.h"

namespace mindspore {
namespace pipeline {
bool TransformOps(const ResourcePtr &res);
}  // namespace pipeline
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_GPIPE_SPLIT_H_
