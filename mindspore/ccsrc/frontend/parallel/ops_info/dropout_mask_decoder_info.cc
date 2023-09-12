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

#include "frontend/parallel/ops_info/dropout_mask_decoder_info.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "ir/value.h"
#include "frontend/parallel/auto_parallel/graph_costmodel.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "frontend/parallel/device_manager.h"
#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/dynamic_creator.h"
#include "frontend/parallel/tensor_layout/tensor_redistribution.h"

namespace mindspore {
namespace parallel {
Status DropoutMaskDecoderPrimitiveInfo::SetCostUnderStrategy(const StrategyPtr &strategy) {
  return SetCostUnderStrategyBase(strategy);
}

Status DropoutMaskDecoderPrimitiveInfo::GetAttrs() {
  MS_LOG(INFO) << name_ << ": The size of dropout_mask_decoder attrs:" << attrs_.size();

  auto input_sz = inputs_shape_.size();
  bool input_sz_ok = input_sz == DROPOUT_MASK_DECODER_INPUTS_SIZE;
  bool output_sz_ok = outputs_shape_.size() == DROPOUT_MASK_DECODER_OUTPUTS_SIZE;
  if (!input_sz_ok || !output_sz_ok) {
    MS_LOG(ERROR) << name_ << ": Inputs shape size: " << input_sz << " or outputs shape size is wrong.";
    return FAILED;
  }

  size_t i_mask_dim_sz = inputs_shape_.at(0).size();

  MS_LOG(INFO) << name_ << " i_mask_dim_sz: " << i_mask_dim_sz;

  if (i_mask_dim_sz != input_mask_dim_sz) {
    MS_LOG(ERROR) << name_ << ": The dim of input_mask should be equal to " << input_mask_dim_sz;
    return FAILED;
  }
  return SUCCESS;
}

Status DropoutMaskDecoderPrimitiveInfo::CheckStrategy(const StrategyPtr &strategy) {
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS) {
    return FAILED;
  }

  Strategies stra = strategy->GetInputDim();
  Dimensions stgy_i_mask_dim = stra.at(0);

  size_t stgy_i_mask_dim_sz = stgy_i_mask_dim.size();

  MS_LOG(INFO) << "stgy_i_mask_dim:" << ShapeToString(stgy_i_mask_dim);

  if (stgy_i_mask_dim_sz != input_mask_dim_sz) {
    MS_LOG(ERROR) << name_ << ": The dimensions of stgy_i_mask_dim is wrong.";
    return FAILED;
  }

  return SUCCESS;
}

Status DropoutMaskDecoderPrimitiveInfo::InferDevMatrixShape() {
  Strategies stra = strategy_->GetInputDim();
  Dimensions i_mask_stgy_dim = stra.at(0);
  dev_matrix_shape_ = i_mask_stgy_dim;

  return SUCCESS;
}

Status DropoutMaskDecoderPrimitiveInfo::InferTensorMap() {
  inputs_tensor_map_.push_back({1, 0});   // input_mask
  outputs_tensor_map_.push_back({1, 0});  // res
  return SUCCESS;
}

std::vector<StrategyPtr> DropoutMaskDecoderPrimitiveInfo::GenerateOpStrategies(int64_t stage_id) {
  std::vector<StrategyPtr> sp_vector;

  return sp_vector;
}

REGISTER(DropoutMaskDecoderPrimitiveInfo);
}  // namespace parallel
}  // namespace mindspore
