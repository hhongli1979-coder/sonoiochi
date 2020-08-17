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

#include "frontend/parallel/ops_info/unique_with_pad_info.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/strategy.h"
#include "frontend/parallel/tensor_layout/tensor_redistribution.h"
#include "pipeline/jit/resource.h"

namespace mindspore {
namespace parallel {

Status UniqueWithPadInfo::CheckStrategy(const StrategyPtr &strategy) {
  MS_EXCEPTION_IF_NULL(strategy);
  size_t strategy_size = strategy->GetInputNumber();
  if (strategy_size != 1) {
    MS_LOG(ERROR) << "Strategy size: " << strategy_size << " is not equal to inputs size: " << 1;
    return FAILED;
  }
  Strategys stra = strategy->GetInputDim();
  Dimensions expect = {1};
  if (stra[0] != expect) {
    MS_LOG(ERROR) << "Strategy should be (1), but got: " << stra[0];
    return FAILED;
  }
  return SUCCESS;
}

Status UniqueWithPadInfo::InferDevMatrixShape() {
  MS_EXCEPTION_IF_NULL(strategy_);
  size_t dev_num = g_device_manager->GetDeviceListByStageId(0).size();
  dev_matrix_shape_ = {SizeToLong(dev_num)};
  return SUCCESS;
}

Status UniqueWithPadInfo::InferTensorMap() {
  TensorMap tensor_map = {-1};
  if (inputs_shape_.empty()) {
    MS_LOG(ERROR) << name_ << "The inputs shape is empty";
    return FAILED;
  }

  inputs_tensor_map_.push_back(tensor_map);
  outputs_tensor_map_.push_back(tensor_map);
  outputs_tensor_map_.push_back(tensor_map);
  return SUCCESS;
}

Status UniqueWithPadInfo::InferMirrorOps() {
  // there is no grad operator for UniqueWithPad 
  return SUCCESS;
}

Status UniqueWithPadInfo::InferTensorInfo() {
  if (inputs_shape_.empty() || outputs_shape_.empty() || inputs_tensor_map_.empty() || outputs_tensor_map_.empty()) {
    MS_LOG(ERROR) << name_ << ": Invalid args";
    return FAILED;
  }
  // infer tensor layout
  TensorLayout input_layout, output_layout;
  if (input_layout.InitFromVector(dev_matrix_shape_, inputs_tensor_map_[0], inputs_shape_[0]) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer input tensor layout failed.";
    return FAILED;
  }
  if (output_layout.InitFromVector(dev_matrix_shape_, outputs_tensor_map_[0], outputs_shape_[0]) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer output tensor layout failed.";
    return FAILED;
  }

  TensorInfo input_tensor_info(input_layout);
  TensorInfo output_tensor_info(output_layout);

  inputs_tensor_info_.push_back(input_tensor_info);
  outputs_tensor_info_.push_back(output_tensor_info);
  outputs_tensor_info_.push_back(output_tensor_info);
  return SUCCESS;
}

std::shared_ptr<Strategys> UniqueWithPadInfo::GenerateBatchStrategies() {
  MS_LOG(EXCEPTION) << "UniqueWithPad does not surpport batch dimension split.";
  std::shared_ptr<Strategys> sp;
  return sp;
}

Status UniqueWithPadInfo::SetCostUnderStrategy(const StrategyPtr &strategy) {
  if (SetCostUnderStrategyBase(strategy) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Set cost under strategy failed.";
    return FAILED;
  }
  return SUCCESS;
}

Status UniqueWithPadInfo::GenerateStrategies(int32_t stage_id) {
  if (inputs_shape_.empty()) {
    MS_LOG(ERROR) << name_ << ": The inputs shape is empty";
    return FAILED;
  }

  std::vector<StrategyPtr> sp_vector;
  // should check input shape first
  Shapes inputs_partitions = {{1}};
  Strategys stras(inputs_partitions);
  StrategyPtr sp = std::make_shared<Strategy>(stage_id, stras);

  if (SetCostUnderStrategy(sp) == SUCCESS) {
    MS_LOG(INFO) << name_ << ": Successfully generated " << " strategy.";
    PrintStrategy(sp);
  }
  return SUCCESS;
}

Status UniqueWithPadInfo::Init(const StrategyPtr &strategy) {
  if (InitWithAutoRepeatCalc(strategy) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Init failed.";
    return FAILED;
  }
  MS_LOG(INFO) << name_ << ": Init success.";
  return SUCCESS;
}

Status UniqueWithPadInfo::InitForCostModel(const StrategyPtr &strategy) {
  if (InitForCostModelWithAutoRepeatCalc(strategy) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Init for cost model failed.";
    return FAILED;
  }

  MS_LOG(INFO) << name_ << ": Init for cost model success.";
  return SUCCESS;
}

Status UniqueWithPadInfo::GetAttrs() {return SUCCESS;}

Status VirtualDatasetInfo::InferAsLossDivisor() {
  // no need to insert div op
  as_loss_divisor_ = 1;
  return SUCCESS;
}

}  // namespace parallel
}  // namespace mindspore
