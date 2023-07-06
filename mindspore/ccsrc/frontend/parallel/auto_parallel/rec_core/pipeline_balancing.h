/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef PARALLEL_AUTO_PARALLEL_PIPELINE_BALANCING_H_
#define PARALLEL_AUTO_PARALLEL_PIPELINE_BALANCING_H_

#include <vector>
#include <string>
#include <map>
#include <memory>
#include "ir/func_graph.h"
#include "frontend/optimizer/opt.h"

namespace mindspore {
namespace parallel {
void PipelineBalancingStep(const FuncGraphManagerPtr &manager);
void PipelineBalancing(const FuncGraphManagerPtr &manager,
                       const std::shared_ptr<std::map<std::string, std::int32_t>> &predefinedCellPositionPtr,
                       const std::shared_ptr<std::map<std::string, double>> &cellProfilingCostPtr, int stage_num);
}  // namespace parallel
}  // namespace mindspore
#endif  // PARALLEL_AUTO_PARALLEL_PIPELINE_BALANCING_H_
