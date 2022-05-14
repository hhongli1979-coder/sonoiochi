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
#include "plugin/device/ascend/optimizer/ir_fission/weight_decay_fission.h"
#include <memory>
#include <vector>
#include <string>
#include "include/common/utils/anfalgo.h"
#include "mindspore/core/ops/core_ops.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t WeightDecayInputSize = 4;
constexpr size_t kIdxWeightDecay = 1;
constexpr size_t kIdxApplyFlag = 2;
constexpr size_t kIdxWeight = 3;
constexpr uint8_t ApplyTrue = 1;

AnfNodePtr CreateNodeBase(const FuncGraphPtr &graph, const std::vector<AnfNodePtr> &new_node_inputs,
                          const AnfNodePtr &node) {
  auto new_node = graph->NewCNode(new_node_inputs);
  MS_EXCEPTION_IF_NULL(new_node);

  new_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  new_node->set_scope(node->scope());
  new_node->set_abstract(node->abstract());

  auto types = {common::AnfAlgo::GetOutputInferDataType(node, 0)};
  auto shapes = {common::AnfAlgo::GetOutputInferShape(node, 0)};
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, new_node.get());

  return new_node;
}

AnfNodePtr CreateNodeOfBinaryOp(const FuncGraphPtr &graph, const string &op_name, const AnfNodePtr &node1,
                                const AnfNodePtr &node2) {
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(op_name)), node1, node2};
  return CreateNodeBase(graph, new_node_inputs, node1);
}

AnfNodePtr CreateCastNode(const FuncGraphPtr &graph, const AnfNodePtr &node, const TypeId &dst_type_id) {
  std::vector<AnfNodePtr> new_node_inputs = {NewValueNode(std::make_shared<Primitive>(kCastOpName)), node};
  auto new_node = graph->NewCNode(new_node_inputs);
  MS_EXCEPTION_IF_NULL(new_node);

  new_node->set_kernel_info(std::make_shared<device::KernelInfo>());
  new_node->set_scope(node->scope());
  new_node->set_abstract(node->abstract());

  auto types = {dst_type_id};
  auto shapes = {common::AnfAlgo::GetOutputInferShape(node, 0)};
  common::AnfAlgo::SetOutputInferTypeAndShape(types, shapes, new_node.get());
  return new_node;
}
}  // namespace

const BaseRef WeightDecayFission::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  return VectorRef({prim::kPrimWeightDecay, Xs});
}

const AnfNodePtr WeightDecayFission::Process(const FuncGraphPtr &graph, const AnfNodePtr &node,
                                             const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  auto weight_decay_cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(weight_decay_cnode);
  const auto ori_inputs = weight_decay_cnode->inputs();
  auto input_size = ori_inputs.size();
  if (input_size < WeightDecayInputSize) {
    MS_LOG(EXCEPTION) << "WeightDecay inputs size is less than 4!";
  }

  auto weight_decay_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, kIdxApplyFlag - 1);
  auto apply_node = ori_inputs[kIdxApplyFlag];
  MS_EXCEPTION_IF_NULL(apply_node);
  auto apply_type_id = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, kIdxApplyFlag - 1);
  auto apply_value_node = apply_node->cast<ValueNodePtr>();
  std::vector<AnfNodePtr> outputs;
  if (apply_value_node != nullptr) {
    auto tensor = GetValue<tensor::TensorPtr>(apply_value_node->value());
    MS_EXCEPTION_IF_NULL(tensor);
    if (apply_type_id != kNumberTypeBool) {
      MS_LOG(EXCEPTION) << "Second input of WeightDecay's type must be bool, but get "
                        << TypeIdToString(kNumberTypeBool);
    }

    uint8_t *apply_value = static_cast<uint8_t *>(tensor->data_c());
    auto apply_size = tensor->DataSize();
    if (apply_size != ((input_size - 2) / 2)) {
      MS_LOG(EXCEPTION) << "Size of apply_flags " << apply_size << " is not equal size of weights "
                        << ((input_size - 2) / 2);
    }

    for (size_t i = 0; i < apply_size; i++) {
      if (apply_value[i] == ApplyTrue) {
        auto weight_type = common::AnfAlgo::GetPrevNodeOutputInferDataType(node, kIdxWeight - 1 + i);
        op_add((op_mul(weight, F.cast(weight_decay, F.dtype(weight))), gradient)) AnfNodePtr cast = nullptr;
        if (weight_type != weight_decay_type) {
          cast = CreateCastNode(graph, ori_inputs[kIdxWeightDecay], weight_type);
        }
        AnfNodePtr weight_mul = nullptr;
        if (cast != nullptr) {
          weight_mul = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxWeight + i], cast);
        } else {
          weight_mul = CreateNodeOfBinaryOp(graph, kMulOpName, ori_inputs[kIdxWeight + i], ori_inputs[kIdxWeightDecay]);
        }
        auto out = CreateNodeOfBinaryOp(graph, kAddOpName, weight_mul, ori_inputs[kIdxWeight + apply_size + i]);
        outputs.push_back(out);
      } else {
        outputs.push_back(ori_inputs[kIdxWeight + apply_size + i]);
      }
    }
  } else {
    MS_LOG(EXCEPTION) << "WeightDecay's Apply_flags are not valuenode!";
  }

  std::vector<AnfNodePtr> make_tuple_inputs = {NewValueNode(prim::kPrimMakeTuple)};
  make_tuple_inputs.insert(make_tuple_inputs.end(), outputs.begin(), outputs.end());
  auto make_tuple = graph->NewCNode(make_tuple_inputs);
  MS_EXCEPTION_IF_NULL(make_tuple);
  return make_tuple;
}
}  // namespace opt
}  // namespace mindspore
