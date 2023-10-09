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

#include "frontend/parallel/ops_info/argmax_info.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/dynamic_creator.h"
#include "frontend/parallel/strategy.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "frontend/parallel/tensor_layout/tensor_redistribution.h"
#include "pipeline/jit/ps/resource.h"

namespace mindspore {
namespace parallel {
Status ArgmaxInfo::GetAttrs() {
  // get reduce axis
  auto iter = attrs_.find(AXIS);
  if (iter == attrs_.end()) {
    MS_LOG(EXCEPTION) << name_ << ": Don't have attr axis.";
  }

  if (iter->second->isa<Int64Imm>()) {
    auto dim = GetValue<int64_t>(iter->second);
    if (dim < 0) {
      int64_t input_dim = SizeToLong(inputs_shape_[0].size());
      dim += input_dim;
    }
    dim_ = LongToSize(dim);
  } else {
    MS_LOG(EXCEPTION) << name_ << " axis should be int64_t.";
  }

  // get attr output_type and cross_batch
  auto output_type_iter = attrs_.find(OUTPUT_TYPE);
  if (output_type_iter != attrs_.end()) {
    MS_EXCEPTION_IF_NULL(output_type_iter->second);
  }

  auto reducemethodcost = std::dynamic_pointer_cast<ReduceMethodCost>(operator_cost());
  if (reducemethodcost == nullptr) {
    MS_LOG(ERROR) << "Cost cast to ReduceMethodCostPtr failed!";
    return FAILED;
  }
  reducemethodcost->set_cross_batch(false);
  return SUCCESS;
}

Status ArgmaxInfo::CheckStrategy(const StrategyPtr &strategy) {
  MS_EXCEPTION_IF_NULL(strategy);
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Invalid strategy";
    return FAILED;
  }

  Strategies stra = strategy->GetInputDim();
  Shape input_strategy = stra.at(0);
  if (input_strategy.at(dim_) != 1) {
    axis_shard_ = true;
  }

  return SUCCESS;
}

Status ArgmaxInfo::InferDevMatrixShape() {
  MS_EXCEPTION_IF_NULL(strategy_);
  std::vector<Dimensions> stra = strategy_->GetInputDim();
  if (stra.empty()) {
    MS_LOG(ERROR) << name_ << ": The strategy is empty";
    return FAILED;
  }

  dev_matrix_shape_ = stra[0];
  return SUCCESS;
}

Status ArgmaxInfo::InferTensorMap() {
  Shape input_tensor_map;
  size_t size = inputs_shape_[0].size();
  for (size_t i = 0; i < size; ++i) {
    input_tensor_map.push_back(SizeToLong(size - i - 1));
  }

  Shape output_tensor_map;
  for (size_t i = 0; i < input_tensor_map.size(); i++) {
    if (dim_ == i) {
      continue;
    }
    output_tensor_map.push_back(input_tensor_map[i]);
  }

  inputs_tensor_map_.push_back(input_tensor_map);    // input
  outputs_tensor_map_.push_back(output_tensor_map);  // output
  return SUCCESS;
}

Status ArgmaxInfo::InferTensorInfo() {
  if (inputs_shape_.empty() || outputs_shape_.empty() || inputs_tensor_map_.empty() || outputs_tensor_map_.empty()) {
    MS_LOG(ERROR) << name_ << ": Invalid args";
    return FAILED;
  }

  TensorLayout input_layout;
  if (input_layout.InitFromVector(dev_matrix_shape_, inputs_tensor_map_[0], inputs_shape_[0]) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer input tensor layout failed, the index is " << 0;
    return FAILED;
  }
  TensorInfo input_tensor_info(input_layout);
  inputs_tensor_info_.push_back(input_tensor_info);

  TensorLayout output_layout;
  if (output_layout.InitFromVector(dev_matrix_shape_, outputs_tensor_map_[0], outputs_shape_[0]) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer output tensor layout failed, the index is " << 0;
    return FAILED;
  }
  TensorInfo output_tensor_info(output_layout);
  outputs_tensor_info_.push_back(output_tensor_info);

  return SUCCESS;
}

Status ArgmaxInfo::InferMirrorOps() {
  mirror_ops_.clear();
  if (inputs_shape_.empty()) {
    MS_LOG(INFO) << name_ << ": The inputs size is empty";
    return SUCCESS;
  }

  if (inputs_tensor_map_.size() != inputs_shape_.size()) {
    MS_LOG(ERROR) << name_ << ": The size of inputs tensor map is not equal to the size of inputs shape";
    return FAILED;
  }

  std::vector<Group> group;
  if (CreateGroupByTensorMap(inputs_tensor_map_[0], &group) != SUCCESS) {
    ReportError(name_ + ": Create group failed.");
    return FAILED;
  }

  if (group.empty()) {
    MS_LOG(INFO) << name_ << ": No need to create mirror ops";
    return SUCCESS;
  }

  OperatorVector mirror_op = CreateMirrorOps(group[0].name(), group[0].GetDevNum());
  mirror_ops_.push_back(mirror_op);  // input

  OperatorVector tmp_mirror_op;  // dim
  mirror_ops_.push_back(tmp_mirror_op);

  mirror_ops_.push_back(mirror_op);  // index
  return SUCCESS;
}

void ArgmaxInfo::ReComputeBatchSplitFlagList() {
  if (InferAttrs() != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << ": Infer attrs failed";
  }

  if (dim_ == 0) {
    MS_LOG(EXCEPTION)
      << name_
      << ": Can not generate batch data parallel strategy since the dim is 0, please set others strategy for it";
  }

  for (size_t i = 0; i < inputs_shape_.size(); ++i) {
    split_flag_list_[i] = true;
  }
}

Status ArgmaxInfo::SetCostUnderStrategy(const StrategyPtr &strategy) { return SetCostUnderStrategyBase(strategy); }

std::vector<StrategyPtr> ArgmaxInfo::GenerateOpStrategies(int64_t stage_id) {
  Shape input0_split(inputs_shape_[0].size(), 1);
  input0_split[dim_] = 0;
  Shapes splittable_inputs = {input0_split};
  Shapes tmp_inputs_shape = {inputs_shape_[0]};

  std::vector<StrategyPtr> sp_vector;
  if (GenerateStrategiesForIndependentInputs(stage_id, tmp_inputs_shape, splittable_inputs, &sp_vector) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << " : Generate strategies for independent inputs() failed.";
  }

  for (auto &sp : sp_vector) {
    if ((sp == nullptr) || sp->GetInputDim().empty()) {
      MS_LOG(EXCEPTION) << name_ << ": The strategy is null or empty";
    }
    Strategies tmp_strategy;
    Dimensions first_input_strategy = sp->GetInputDim()[0];
    for (size_t i = 0; i < inputs_shape_.size(); ++i) {
      tmp_strategy.push_back(first_input_strategy);
    }
    sp->ResetInputs(tmp_strategy);
  }
  return sp_vector;
}

Status ArgmaxInfo::InferGroup() {
  int64_t rank = g_device_manager->global_rank();
  DeviceMatrix dev_matrix(rank, g_device_manager->GetDeviceListInThisStage(), dev_matrix_shape_);

  RankList group_devices;
  if (dev_matrix.GetDevicesAlongDim(SizeToUlong(dim_), &group_devices) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Create group failed.";
    return FAILED;
  }

  MS_LOG(INFO) << name_ << ": The group ranks is " << group_devices;
  if (g_device_manager->CreateGroup(group_devices, &group_) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": create reduce group failed in table row split.";
    return FAILED;
  }
  return SUCCESS;
}

ReplaceGraphPtr ArgmaxInfo::replace_graph(const CNodePtr &cnode) {
  if (!axis_shard_) {
    return replace_graph_;
  }

  GenerateGraph gen_g = GenerateGraph(attrs_);
  if (gen_g.Init(cnode) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << "GenerateGraph Init failed";
  }

  OperatorAttrs attrs = {std::make_pair(AXIS, MakeValue(dim_))};
  auto argmax_with_value = gen_g.PushBack({gen_g.NewOpInst(op_name_, attrs), gen_g.virtual_input_node()});
  auto offset = gen_g.PushBack({gen_g.NewOpInst(TUPLE_GETITEM), argmax_with_value, CreatInt64Imm(0)});
  offset = gen_g.PushBack({gen_g.NewOpInst(EXPAND_DIMS), offset, CreatInt64Imm(0)});
  auto value = gen_g.PushBack({gen_g.NewOpInst(TUPLE_GETITEM), argmax_with_value, CreatInt64Imm(1)});
  value = gen_g.PushBack({gen_g.NewOpInst(EXPAND_DIMS), value, CreatInt64Imm(0)});

  if (InferGroup() != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << ": Infer Group failed.";
  }
  attrs = {std::make_pair(GROUP, MakeValue(group_.name()))};
  auto offsets = gen_g.PushBack({gen_g.NewOpInst(ALL_GATHER, attrs), offset});
  auto values = gen_g.PushBack({gen_g.NewOpInst(ALL_GATHER, attrs), value});

  attrs = {std::make_pair(AXIS, MakeValue(0))};
  auto base = gen_g.PushBack({gen_g.NewOpInst(reduce_op_name_, attrs), values});

  std::vector<int64_t> perm;
  for (size_t i = 1; i < inputs_shape_[0].size(); i++) {
    perm.push_back(IntToSize(i));
  }
  perm.push_back(0);
  offsets = gen_g.PushBack({gen_g.NewOpInst(TRANSPOSE), offsets, CreateTuple(perm)});

  int64_t slice_num = dev_matrix_shape_.at(dim_);
  int64_t slice_size = inputs_shape_[0][dim_] / slice_num;
  auto mul = gen_g.PushBack({gen_g.NewOpInst(MUL), base, CreateInt32Tensor(slice_size)});

  attrs = {std::make_pair(BATCH_DIM, MakeValue(dim_))};
  auto gather = gen_g.PushBack({gen_g.NewOpInst(GATHERV2, attrs), offsets, base, CreatInt64Imm(dim_)});

  auto add = gen_g.PushBack({gen_g.NewOpInst(ADD), mul, gather});

  std::vector<std::pair<AnfNodePtr, int64_t>> input_nodes = {std::make_pair(argmax_with_value, 1)};
  replace_graph_ = std::make_shared<std::pair<std::vector<std::pair<AnfNodePtr, int64_t>>, AnfNodePtr>>(
    std::make_pair(input_nodes, add));

  return replace_graph_;
}

REGISTER(ArgmaxInfo);
REGISTER(ArgminInfo);
}  // namespace parallel
}  // namespace mindspore
