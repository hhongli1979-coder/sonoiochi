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

#include "frontend/parallel/ops_info/topk_info.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "frontend/parallel/device_matrix.h"
#include "frontend/parallel/strategy.h"
#include "frontend/parallel/tensor_layout/tensor_redistribution.h"
#include "backend/optimizer/common/helper.h"
#include "frontend/parallel/context.h"
#include "pipeline/jit/resource.h"

namespace mindspore {
namespace parallel {
Status TopKInfo::GetAttrs() {
  if (input_value_[1] == nullptr) {
    MS_LOG(ERROR) << name_ << ": input_value_[1] is nullptr.";
    return FAILED;
  }
  parameter_k_ = input_value_[1]->cast<Int32ImmPtr>()->value();

  auto sorted_iter = attrs_.find(SORTED);
  if (sorted_iter != attrs_.end()) {
    MS_EXCEPTION_IF_NULL(sorted_iter->second);
    if (sorted_iter->second->isa<BoolImm>()) {
      sorted_ = sorted_iter->second->cast<BoolImmPtr>()->value();
    } else {
      MS_LOG(ERROR) << name_ << ": The value of sorted is not bool";
      return FAILED;
    }
  } else {
    MS_LOG(ERROR) << name_ << ": Can not find the sorted attr";
    return FAILED;
  }

  return SUCCESS;
}

Status TopKInfo::CheckStrategy(const StrategyPtr &strategy) {
  MS_EXCEPTION_IF_NULL(strategy);
  if (CheckStrategyValue(strategy, inputs_shape_) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Invalid strategy";
    return FAILED;
  }
  std::vector<Dimensions> stra = strategy->GetInputDim();
  auto last_dim = stra[0].size() - 1;
  if (stra[0][last_dim] != 1) {
    MS_LOG(ERROR) << name_ << ": The last axis can't be splited";
    return FAILED;
  }
  return SUCCESS;
}

Status TopKInfo::InferDevMatrixShape() {
  MS_EXCEPTION_IF_NULL(strategy_);
  std::vector<Dimensions> stra = strategy_->GetInputDim();
  if (stra.empty()) {
    MS_LOG(ERROR) << name_ << "The strategy is empty";
    return FAILED;
  }

  dev_matrix_shape_ = stra[0];
  return SUCCESS;
}

Status TopKInfo::InferTensorMap() {
  TensorMap tensor_map;
  if (inputs_shape_.empty()) {
    MS_LOG(ERROR) << name_ << "The inputs shape is empty";
    return FAILED;
  }

  // cannot use dev_matrix_shape_ replace inputs_shape_[0], because it may not be fully split in all devices.
  int32_t size = SizeToInt(inputs_shape_[0].size());
  for (int i = 0; i < size; ++i) {
    tensor_map.push_back(size - i - 1);
  }
  inputs_tensor_map_.push_back(tensor_map);

  auto stra = strategy_->GetInputDim();
  auto last_dim = stra[0].size() - 1;
  // if last dimension is splited, the output of last dimension if full
  if (stra[0][last_dim] != 1) {
    tensor_map[last_dim] = MAP_NONE;
  }
  for (size_t i = 0; i < outputs_shape_.size(); ++i) {
    outputs_tensor_map_.push_back(tensor_map);
  }
  return SUCCESS;
}

Status TopKInfo::InferMirrorOps() {
  mirror_ops_.clear();
  if (inputs_tensor_map_.empty()) {
    MS_LOG(ERROR) << name_ << ": The inputs tensor map is empty";
    return FAILED;
  }

  Shape input_tensor_map = inputs_tensor_map_[0];
  std::vector<Group> group;
  if (CreateGroupByTensorMap(input_tensor_map, &group) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Create group for input failed.";
    return FAILED;
  }

  OperatorVector mirror_op;
  if (group.empty()) {
    MS_LOG(INFO) << name_ << ": The mirror group is empty.";
    return SUCCESS;
  } else {
    mirror_op = CreateMirrorOps(group[0].name(), group[0].GetDevNum());
    mirror_ops_.push_back(mirror_op);
    std::string group_name = group[0].name();
    MS_LOG(INFO) << name_ << " : Create the mirror ops success, the group name is " << group_name;
  }
  OperatorVector empty_op;
  // last input is parameter k, no backward operation
  mirror_ops_.push_back(empty_op);

  return SUCCESS;
}

Status TopKInfo::InferTensorInfo() {
  if (inputs_shape_.empty() || outputs_shape_.empty() || inputs_tensor_map_.empty() || outputs_tensor_map_.empty()) {
    MS_LOG(ERROR) << name_ << ": Invalid args";
    return FAILED;
  }

  TensorLayout input_layout, output_layout;
  // infer tensor layout
  if (input_layout.InitFromVector(dev_matrix_shape_, inputs_tensor_map_[0], inputs_shape_[0]) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer input tensor layout failed.";
    return FAILED;
  }
  TensorInfo input_tensor_info(input_layout);
  inputs_tensor_info_.push_back(input_tensor_info);

  auto dim_size = inputs_shape_[0].size();
  auto last_dim = dim_size - 1;
  auto stra = strategy_->GetInputDim();
  Shape input_slice_shape = input_tensor_info.slice_shape();
  if ((stra[0][last_dim] != 1) && (parameter_k_ >= input_slice_shape[last_dim])) {
    MS_LOG(ERROR) << name_ << "There is too few conditates in last dimension, can't split last dimension";
    return FAILED;
  }

  if (output_layout.InitFromVector(dev_matrix_shape_, outputs_tensor_map_[0], outputs_shape_[0]) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer output tensor layout failed.";
    return FAILED;
  }
  for (size_t i = 0; i < outputs_shape_.size(); ++i) {
    TensorInfo output_tensor_info(output_layout);
    outputs_tensor_info_.push_back(output_tensor_info);
  }

  return SUCCESS;
}

Status TopKInfo::InferIndexOffset() {
  CheckGlobalDeviceManager();
  size_t rank = g_device_manager->global_rank();
  auto input_shape = inputs_shape_.at(0);
  auto stra = strategy_->GetInputDim()[0];
  auto last_dim = stra.size() - 1;

  if ((input_shape[last_dim] % stra[last_dim]) != 0) {
    MS_LOG(ERROR) << name_ << ": Last dimension can't be splited by strategy.";
    return FAILED;
  }
  int64_t slice_size = input_shape[last_dim] / stra[last_dim];
  index_offset_ = (rank % stra[last_dim]) * slice_size;
  /*
   * The offset of first device in the group is 0, TensorAdd it to index will be optimized.
   * Graph on first device will be different from others. The execution order will also differ,
   * make allgather error.
   *
   * Add 1 to offset to avoid this, but must sub 1 from the final index.
   */
  index_offset_++;
  return SUCCESS;
}

mindspore::tensor::TensorPtr TopKInfo::CreateRowTensor(int32_t k) {
  auto input_shape = inputs_tensor_info_.at(0).slice_shape();
  std::vector<int64_t> tensor_data;
  int rows = 1;
  for (size_t i = 0; i < input_shape.size() - 1; ++i) {
    rows *= input_shape[i];
  }
  for (auto i = 0; i < rows; ++i) {
    for (auto j = 0; j < k; j++) {
      tensor_data.push_back(i);
    }
  }
  mindspore::tensor::TensorPtr tensor_ptr = std::make_shared<mindspore::tensor::Tensor>(tensor_data, kInt32);

  return tensor_ptr;
}

Status TopKInfo::InferGroup() {
  auto stra = strategy_->GetInputDim().at(0);
  size_t last_dim = stra.size() - 1;

  CheckGlobalDeviceManager();
  MS_EXCEPTION_IF_NULL(g_device_manager);
  RankList dev_list = g_device_manager->GetDeviceListByStageId(stage_id_);
  int32_t rank = g_device_manager->global_rank();
  DeviceMatrix dev_matrix(rank, dev_list, dev_matrix_shape_);
  RankList group_devices;
  if (dev_matrix.GetDevicesAlongDim(SizeToUint(last_dim), &group_devices) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Create group failed.";
    return FAILED;
  }
  if (group_devices.size() == 1) {
    MS_LOG(INFO) << "the group is empty";
    return SUCCESS;
  }

  group_ = g_device_manager->CreateGroup(group_devices);
  return SUCCESS;
}

AnfNodePtr TopKInfo::GatherTensors(GenerateGraph *gen_g, const AnfNodePtr &input_node) {
  auto stra = strategy_->GetInputDim().at(0);
  size_t size = stra.size();
  int32_t last_dim = size - 1;
  auto group_size = SizeToInt(group_.GetDevNum());
  // gather
  Attr attr_group = std::make_pair(GROUP, MakeValue(group_.name()));
  OperatorAttrs attrs = {attr_group};
  auto all_tensors = gen_g->PushBack({gen_g->NewOpInst(ALL_GATHER, attrs), input_node});
  // split
  Attr attr_split_axis = std::make_pair(AXIS, MakeValue(0));
  Attr attr_split_num = std::make_pair(OUTPUT_NUM, MakeValue(group_size));
  OperatorAttrs attrs_split = {attr_split_axis, attr_split_num};
  auto split = gen_g->PushBack({gen_g->NewOpInst(SPLIT, attrs_split), all_tensors});
  // concat
  Attr attr_concat_axis = std::make_pair(AXIS, MakeValue(last_dim));
  OperatorAttrs attrs_concat = {attr_concat_axis};
  auto concat = gen_g->PushBack({gen_g->NewOpInst(CONCAT, attrs_concat), split});

  return concat;
}

AnfNodePtr TopKInfo::ReshapeTensor(GenerateGraph *gen_g, const AnfNodePtr &input_node,
                                   const std::vector<int32_t> &shape) {
  auto shape_value = MakeValue(shape);
  return gen_g->PushBack({gen_g->NewOpInst(RESHAPE), input_node, ValuePtrToAnfNodePtr(shape_value)});
}

AnfNodePtr TopKInfo::GetIndexOutput(GenerateGraph *gen_g, const AnfNodePtr &index1, const AnfNodePtr &index2) {
  auto row_tensor = CreateRowTensor(parameter_k_);
  ValuePtr value_ptr = MakeValue(row_tensor);
  auto anf_node_ptr = ValuePtrToAnfNodePtr(value_ptr);
  std::vector<int32_t> shape = {-1, parameter_k_};
  auto reshape = ReshapeTensor(gen_g, anf_node_ptr, shape);
  auto expand_dims1 = gen_g->PushBack({gen_g->NewOpInst(EXPAND_DIMS), index2, CreatInt32Imm(-1)});
  auto expand_dims2 = gen_g->PushBack({gen_g->NewOpInst(EXPAND_DIMS), reshape, CreatInt32Imm(-1)});
  Attr attr_concat_axis = std::make_pair(AXIS, MakeValue(-1));
  OperatorAttrs attrs_concat = {attr_concat_axis};
  std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple), expand_dims2, expand_dims1};
  auto make_tuple = gen_g->PushBack(make_tuple_inputs);
  auto concat = gen_g->PushBack({gen_g->NewOpInst(CONCAT, attrs_concat), make_tuple});
  return gen_g->PushBack({gen_g->NewOpInst(GATHER_ND), index1, concat});
}

AnfNodePtr CreatTupleGetItemNode(size_t output_idx) {
  auto idx = NewValueNode(SizeToInt(output_idx));
  MS_EXCEPTION_IF_NULL(idx);
  auto imm = std::make_shared<Int32Imm>(SizeToInt(output_idx));
  auto abstract_scalar = std::make_shared<abstract::AbstractScalar>(imm);
  idx->set_abstract(abstract_scalar);
  return idx->cast<AnfNodePtr>();
}

Status TopKInfo::ComputeReplaceGraph(const CNodePtr &cnode) {
  GenerateGraph gen_g = GenerateGraph();
  if (gen_g.Init(cnode) != SUCCESS) {
    MS_LOG(ERROR) << "GenerateGraph Init failed";
    return FAILED;
  }
  if (InferIndexOffset() != SUCCESS) {
    return FAILED;
  }
  if (InferGroup() != SUCCESS) {
    return FAILED;
  }
  auto group_size = SizeToInt(group_.GetDevNum());
  // first layer TopK
  auto topk1 = gen_g.PushBack({gen_g.NewOpInst(TOPK), gen_g.virtual_input_node(), CreatInt32Imm(parameter_k_)});
  auto value1 = gen_g.PushBack({NewValueNode(prim::kPrimTupleGetItem), topk1, CreatTupleGetItemNode(0)});
  auto index1 = gen_g.PushBack({NewValueNode(prim::kPrimTupleGetItem), topk1, CreatTupleGetItemNode(1)});
  auto index1_add = gen_g.PushBack({gen_g.NewOpInst(TENSOR_ADD), index1, CreateInt32Tensor(index_offset_)});
  // gather in group
  auto value1_all = GatherTensors(&gen_g, value1);
  auto index1_all = GatherTensors(&gen_g, index1_add);

  // second layer TopK
  Attr attr_sorted = std::make_pair(SORTED, MakeValue(sorted_));
  OperatorAttrs attrs_topk = {attr_sorted};
  auto topk2 = gen_g.PushBack({gen_g.NewOpInst(TOPK, attrs_topk), value1_all, CreatInt32Imm(parameter_k_)});
  auto value2 = gen_g.PushBack({NewValueNode(prim::kPrimTupleGetItem), topk2, CreatTupleGetItemNode(0)});
  auto index2 = gen_g.PushBack({NewValueNode(prim::kPrimTupleGetItem), topk2, CreatTupleGetItemNode(1)});

  // get index output
  std::vector<int32_t> index2_shape = {-1, parameter_k_};
  auto index2_reshape = ReshapeTensor(&gen_g, index2, index2_shape);
  std::vector<int32_t> index1_shape = {-1, group_size * parameter_k_};
  auto index1_reshape = ReshapeTensor(&gen_g, index1_all, index1_shape);
  auto gather_nd = GetIndexOutput(&gen_g, index1_reshape, index2_reshape);
  auto slice_shape = inputs_tensor_info_.at(0).slice_shape();
  std::vector<int32_t> out_shape;
  (void)std::transform(slice_shape.begin(), slice_shape.end(), std::back_inserter(out_shape),
                       [](const int64_t &value) { return static_cast<int32_t>(value); });
  out_shape[out_shape.size() - 1] = parameter_k_;
  auto index_out_1 = ReshapeTensor(&gen_g, gather_nd, out_shape);
  /*
   * The offset of first device in the group is 0, TensorAdd it to index will be optimized.
   * Graph on first device will be different from others. The execution order will also differ,
   * make allgather error.
   *
   * Add 1 to offset to avoid this, but must sub 1 from the final index.
   */
  auto index_out = gen_g.PushBack({gen_g.NewOpInst(SUB), index_out_1, CreateInt32Tensor(1)});

  // replace graph
  std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple), value2, index_out};
  auto make_tuple = gen_g.PushBack(make_tuple_inputs);
  std::vector<std::pair<AnfNodePtr, int>> input_nodes = {std::make_pair(topk1, 1)};
  replace_graph_ = std::make_shared<std::pair<std::vector<std::pair<AnfNodePtr, int>>, AnfNodePtr>>(
    std::make_pair(input_nodes, make_tuple));
  return SUCCESS;
}

ReplaceGraphPtr TopKInfo::replace_graph(const CNodePtr &cnode) {
  auto stra = strategy_->GetInputDim();
  auto last_dim = stra[0].size() - 1;
  if (stra[0][last_dim] != 1) {
    if (ComputeReplaceGraph(cnode) != SUCCESS) {
      MS_LOG(EXCEPTION) << name_ << ": ComputeReplaceGraph failed.";
    }
    return replace_graph_;
  }
  return nullptr;
}

Status TopKInfo::SetCostUnderStrategy(const StrategyPtr &strategy) { return SetCostUnderStrategyBase(strategy); }

Status TopKInfo::GenerateStrategies(int32_t stage_id) {
  if (InferAttrs() != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Infer attrs failed";
    return FAILED;
  }
  if (inputs_shape_.empty()) {
    MS_LOG(ERROR) << name_ << ": The inputs shape is empty";
    return FAILED;
  }
  Shape input_split;
  for (size_t i = 0; i < inputs_shape_[0].size() - 1; ++i) {
    input_split.push_back(1);
  }
  // last dimension is not splitable
  input_split.push_back(0);

  Shapes splittable_input = {input_split};
  Shapes tmp_inputs_shape = {inputs_shape_[0]};

  std::vector<StrategyPtr> sp_vector;
  if (GenerateStrategiesForIndependentInputs(stage_id, tmp_inputs_shape, splittable_input, &sp_vector) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Generate strategies failed";
    return FAILED;
  }

  size_t success = 0;
  for (auto &sp : sp_vector) {
    PrintStrategy(sp);
    if (SetCostUnderStrategy(sp) == SUCCESS) {
      success++;
      MS_LOG(INFO) << name_ << ": Successfully generated " << success << " strategy.";
      PrintStrategy(sp);
    }
  }
  return SUCCESS;
}

Status TopKInfo::InferAsLossDivisor() {
  if (!ParallelContext::GetInstance()->loss_repeated_mean()) {
    as_loss_divisor_ = 1;
    return SUCCESS;
  }

  if (outputs_tensor_map_.empty()) {
    MS_LOG(ERROR) << name_ << ": The outputs tensor map is empty.";
    return FAILED;
  }

  if (outputs_tensor_map_[0].empty()) {
    as_loss_divisor_ = SizeToInt(global_device_list_.size());
    MS_LOG(INFO) << name_ << ": The output is a scalar, use the dev size " << as_loss_divisor_ << ", loss divisor.";
    return SUCCESS;
  }

  as_loss_divisor_ = ComputeRepeatDeviceNumByTensorMap(dev_matrix_shape_, outputs_tensor_map_[0]);
  MS_LOG(INFO) << name_ << ": the dev matrix shape is " << ShapeToString(dev_matrix_shape_)
               << ", the output tensor map is " << ShapeToString(outputs_tensor_map_[0]) << ", loss divisor is "
               << as_loss_divisor_;
  return SUCCESS;
}

Status TopKInfo::Init(const StrategyPtr &strategy) {
  if (InitWithAutoRepeatCalc(strategy) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Init failed.";
    return FAILED;
  }
  MS_LOG(INFO) << name_ << ": Init success.";
  return SUCCESS;
}

Status TopKInfo::InitForCostModel(const StrategyPtr &strategy) {
  if (InitForCostModelWithAutoRepeatCalc(strategy) != SUCCESS) {
    MS_LOG(ERROR) << name_ << ": Init for cost model failed.";
    return FAILED;
  }

  MS_LOG(INFO) << name_ << ": Init for cost model success.";
  return SUCCESS;
}
}  // namespace parallel
}  // namespace mindspore
