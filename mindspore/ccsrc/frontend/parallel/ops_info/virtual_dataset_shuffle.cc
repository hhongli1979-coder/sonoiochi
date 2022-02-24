/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "frontend/parallel/ops_info/virtual_dataset_shuffle.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "ir/value.h"
#include "ir/tensor.h"
#include "ir/dtype/number.h"
#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "frontend/parallel/strategy.h"
#include "include/common/utils/parallel_context.h"
#include "frontend/parallel/tensor_layout/tensor_redistribution.h"
#include "frontend/parallel/graph_util/node_info.h"

namespace mindspore {
namespace parallel {
Status VirtualDatasetShuffleInfo::InferTensorMap() {
  for (auto shp : inputs_shape_) {
    TensorMap out_tensor_map;
    TensorMap in_tensor_map;
    for (size_t i = 0; i < shp.size(); ++i) {
      in_tensor_map.push_back(MAP_NONE);
      out_tensor_map.push_back(MAP_NONE);
    }
    out_tensor_map[0] = shp.size() - 1;
    inputs_tensor_map_.push_back(in_tensor_map);
    outputs_tensor_map_.push_back(out_tensor_map);
  }

  return SUCCESS;
}

Status VirtualDatasetShuffleInfo::GetAttrs() {
  auto index_iter = attrs_.find(INDEX);
  if (index_iter != attrs_.end()) {
    MS_EXCEPTION_IF_NULL(index_iter->second);
    if (index_iter->second->isa<Int64Imm>()) {
      int64_t dataset_index = index_iter->second->cast<Int64ImmPtr>()->value();
      dataset_index_ = dataset_index > 0 ? dataset_index : 0;
    } else {
      MS_LOG(ERROR) << name_ << ": The type of dataset index is not int64.";
      return FAILED;
    }
  }
  return SUCCESS;
}

Status VirtualDatasetShuffleInfo::InferDevMatrixShape() {
  Strategys stra = strategy_->GetInputDim();
  dev_matrix_shape_ = stra[0];
  dev_matrix_shape_[0] = shuffle_group_size_;
  return SUCCESS;
}

Status VirtualDatasetShuffleInfo::CheckStrategy(const StrategyPtr &strategy) {
  Strategys stras = strategy->GetInputDim();
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Invalid strategy.";
    return FAILED;
  }
  for (Dimensions stra : stras) {
    for (auto dim : stra) {
      if (dim != 1) {
        MS_LOG(ERROR) << name_ << " : Invalid strategy, the virtual_dataset_shuffle cannot be split";
        return FAILED;
      }
    }
  }
  auto dataset_strategy = ParallelContext::GetInstance()->dataset_strategy();
  if (!dataset_strategy.empty()) {
    shuffle_group_size_ = dataset_strategy[dataset_index_][0];
  } else {
    shuffle_group_size_ = stage_device_size_;
  }
  return SUCCESS;
}

Status VirtualDatasetShuffleInfo::SetCostUnderStrategy(const StrategyPtr &strategy) {
  return SetCostUnderStrategyBase(strategy);
}

std::vector<StrategyPtr> VirtualDatasetShuffleInfo::GenerateOpStrategies(int64_t stage_id) {
  Shape input0_split;
  input0_split.emplace_back(0);
  Shapes splittable_inputs = {input0_split};
  std::vector<StrategyPtr> sp_vector;
  if (GenerateStrategiesForIndependentInputs(stage_id, inputs_shape_, splittable_inputs, &sp_vector) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << ": GenerateStrategiesForIndependentInputs failed";
  }
  return sp_vector;
}

/*
Status VirtualDatasetShuffleInfo::ComputeReplaceGraph(const CNodePtr &cnode) {
  GenerateGraph gen_g = GenerateGraph(attrs_);
  if (gen_g.Init(cnode) != SUCCESS) {
    MS_LOG(ERROR) << "GenerateGraph Init failed";
    return FAILED;
  }
  MS_LOG(INFO) << "Replacing virtual dataset shuffle node";
  std::vector<parallel::Group> groups;
  CreateGroupByDim(0, &groups);
  int64_t group_size = groups[0].GetDevNum();
  auto device_list = groups[0].GetDevicesList();
  int64_t group_index = std::find_if(device_list.begin(), device_list.end(),
                                     [](Device device) { return device.rank() == g_device_manager->global_rank(); }) -
                        device_list.begin();
  MS_LOG(INFO) << "Current rank is: " << g_device_manager->global_rank() << ", the group_index is: " << group_index;
  Shape slice_begin = {group_index};
  Shape slice_end = {group_index + 1};
  Shape slice_strides = {1};
  Shape slice_shape = inputs_shape_[0];
  slice_shape[0] = slice_shape[0] / group_size;
  slice_shape.insert(slice_shape.begin(), group_size);
  MS_LOG(INFO) << "The slice shape is :" << slice_shape;
  auto reshape = gen_g.PushBack({gen_g.NewOpInst(RESHAPE), gen_g.virtual_input_node(), CreateTuple(slice_shape)});
  std::vector<int64_t> perm_n = {group_size};
  auto perm_n_ptr = std::make_shared<mindspore::tensor::Tensor>(perm_n, kInt32);
  auto virtual_rand_index_node = gen_g.NewOpInst(VIRTUAL_RAND_INDEX);
  auto virtual_rand_index_prim = GetValueNode<PrimitivePtr>(virtual_rand_index_node);
  virtual_rand_index_prim->AddAttr("group_size", MakeValue(group_size));
  virtual_rand_index_prim->AddAttr("group_index", MakeValue(group_index));
  auto virtual_rand_index = gen_g.PushBack({virtual_rand_index_node, ValuePtrToAnfNodePtr(perm_n_ptr)});
  auto gather = gen_g.PushBack({gen_g.NewOpInst(GATHERV2), reshape, virtual_rand_index, CreatInt64Imm(0)});
  Shape last_slice_shape = inputs_shape_[0];
  last_slice_shape[0] = last_slice_shape[0] / group_size;
  auto last_reshape = gen_g.PushBack({gen_g.NewOpInst(RESHAPE), gather, CreateTuple(last_slice_shape)});
  std::vector<std::pair<AnfNodePtr, int64_t>> input_nodes = {std::make_pair(reshape, 1)};
  replace_graph_ = std::make_shared<std::pair<std::vector<std::pair<AnfNodePtr, int64_t>>, AnfNodePtr>>(
    std::make_pair(input_nodes, last_reshape));
  return SUCCESS;
}
*/


Status VirtualDatasetShuffleInfo::ComputeReplaceGraph(const CNodePtr &cnode) {
  GenerateGraph gen_g = GenerateGraph(attrs_);
  if (gen_g.Init(cnode) != SUCCESS) {
    MS_LOG(ERROR) << "GenerateGraph Init failed";
    return FAILED;
  }
  MS_LOG(INFO) << "Replacing virtual dataset shuffle node";
  std::vector<parallel::Group> groups;
  CreateGroupByDim(0, &groups);
  int64_t group_size = groups[0].GetDevNum();
  auto device_list = groups[0].GetDevicesList();
  if (inputs_shape_.empty() || inputs_shape_[0].empty()) {
    MS_LOG(EXCEPTION) << "The dataset has empty input";
  }
  int64_t total_batch_size = inputs_shape_[0][0];
  int64_t group_index = std::find_if(device_list.begin(), device_list.end(),
                                     [](Device device) { return device.rank() == g_device_manager->global_rank(); }) -
                        device_list.begin();
  MS_LOG(INFO) << "Current rank is: " << g_device_manager->global_rank() << ", the group_index is: " << group_index;

  std::vector<int64_t> perm_n = {total_batch_size};
  auto perm_n_ptr = std::make_shared<mindspore::tensor::Tensor>(perm_n, kInt32);
  auto virtual_rand_index_node = gen_g.NewOpInst(VIRTUAL_RAND_INDEX);
  auto virtual_rand_index_prim = GetValueNode<PrimitivePtr>(virtual_rand_index_node);
  virtual_rand_index_prim->AddAttr("group_size", MakeValue(group_size));
  virtual_rand_index_prim->AddAttr("group_index", MakeValue(group_index));
  virtual_rand_index_prim->AddAttr("batch_size", MakeValue(total_batch_size));
  auto virtual_rand_index = gen_g.PushBack({virtual_rand_index_node, ValuePtrToAnfNodePtr(perm_n_ptr)});
  auto gather = gen_g.PushBack({gen_g.NewOpInst(GATHERV2), gen_g.virtual_input_node(), virtual_rand_index, CreatInt64Imm(0)});
  std::vector<std::pair<AnfNodePtr, int64_t>> input_nodes = {std::make_pair(gather, 1)};
  replace_graph_ = std::make_shared<std::pair<std::vector<std::pair<AnfNodePtr, int64_t>>, AnfNodePtr>>(
    std::make_pair(input_nodes, gather));
  return SUCCESS;
}

ReplaceGraphPtr VirtualDatasetShuffleInfo::replace_graph(const CNodePtr &cnode) {
  if (ComputeReplaceGraph(cnode) != SUCCESS) {
    MS_LOG(EXCEPTION) << name_ << ": ComputeReplaceGraph failed.";
  }
  return replace_graph_;
}
}  // namespace parallel
}  // namespace mindspore
