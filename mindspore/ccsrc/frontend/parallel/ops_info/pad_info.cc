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

#include <utility>
#include <algorithm>
#include <functional>

#include "frontend/parallel/dynamic_creator.h"
#include "frontend/parallel/ops_info/pad_info.h"
#include "frontend/parallel/graph_util/generate_graph.h"

namespace mindspore {
namespace parallel {
Status PadInfo::GetAttrs() {
  input_dim_ = inputs_shape_.at(0).size();
  not_pad_dims_ = std::vector<bool>(input_dim_, false);

  // Get paddings
  auto paddings_attr_iter = attrs_.find(kAttrPaddings);
  if (paddings_attr_iter == attrs_.end()) {
    MS_LOG(ERROR) << name_ << ": Can not find the attribution of " << kAttrPaddings;
    return FAILED;
  }
  MS_EXCEPTION_IF_NULL(paddings_attr_iter->second);
  auto paddings = GetValue<std::vector<std::vector<int64_t>>>(paddings_attr_iter->second);

  for (size_t i = 0; i < input_dim_; ++i) {
    not_pad_dims_[i] = paddings[i][0] == 0 && paddings[i][1] == 0;
  }
  return SUCCESS;
}

Status PadInfo::CheckStrategy(const StrategyPtr &strategy) {
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS) {
    return FAILED;
  }

  Strategies strategies = strategy->GetInputDim();
  auto x_strategy = strategies.at(0);

  for (size_t i = 0; i < input_dim_; ++i) {
    if (x_strategy[i] > 1 && !not_pad_dims_[i]) {
      MS_LOG(ERROR) << name_ << ": It is not support slice the pad dims " << i << ", strategy is "
                    << StrategyToString(strategies);
      return FAILED;
    }
  }
  return SUCCESS;
}

Status PadInfo::InferDevMatrixShape() {
  auto x_strategy = strategy_->GetInputDim().at(0);
  dev_matrix_shape_ = x_strategy;
  return SUCCESS;
}

Status PadInfo::InferTensorMap() {
  inputs_tensor_map_.clear();
  outputs_tensor_map_.clear();

  Shape x_tensor_map;
  Shape out_tensor_map;
  for (size_t i = 0; i < input_dim_; ++i) {
    x_tensor_map.push_back(input_dim_ - i - 1);
    out_tensor_map.push_back(input_dim_ - i - 1);
  }
  inputs_tensor_map_.push_back(x_tensor_map);
  outputs_tensor_map_.push_back(out_tensor_map);
  return SUCCESS;
}

std::vector<StrategyPtr> PadInfo::GenerateOpStrategies(int64_t stage_id) {
  Shape input_split;
  std::for_each(not_pad_dims_.begin(), not_pad_dims_.end(), [&input_split](bool is_not_pad) {input_split.push_back(is_not_pad);});

  // to generate the first input's strategy
  Shapes splittable_input = {input_split};
  Shapes tmp_inputs_shape = {inputs_shape_[0]};

  std::vector<StrategyPtr> sp_vector;
  if (GenerateStrategiesForIndependentInputs(stage_id, tmp_inputs_shape, splittable_input, &sp_vector) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << ": Generate strategies failed";
  }

  return sp_vector;
}

REGISTER(PadInfo);
}  // namespace parallel
}  // namespace mindspore
