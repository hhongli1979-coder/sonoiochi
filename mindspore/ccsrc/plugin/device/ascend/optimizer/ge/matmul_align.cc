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
#include "plugin/device/ascend/optimizer/ge/matmul_align.h"

#include <memory>
#include <vector>
#include <queue>
#include "ops/math_ops.h"
#include "ops/other_ops.h"
#include "ops/framework_ops.h"
#include "ir/graph_utils.h"
#include "include/common/utils/utils.h"
#include "include/common/utils/parallel_context.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
namespace {
constexpr int64_t kAlignSize = 16;
constexpr int64_t kDstAlignSize = 256;
ShapeVector GetNodeShape(const AnfNodePtr &anode) {
  MS_EXCEPTION_IF_NULL(anode->abstract());
  auto node_shape = anode->abstract()->BuildShape();
  MS_EXCEPTION_IF_NULL(node_shape);
  auto node_shape_element = node_shape->cast<abstract::ShapePtr>()->shape();
  return node_shape_element;
}

AnfNodePtr GetInputNodeWithFilter(const AnfNodePtr &node,
                                  std::function<std::pair<bool, size_t>(const CNodePtr &)> filter) {
  std::queue<AnfNodePtr> anf_queue;
  anf_queue.push(node);
  while (!anf_queue.empty()) {
    auto queue_end = anf_queue.front();
    anf_queue.pop();
    if (!queue_end->isa<CNode>()) {
      return queue_end;
    }
    auto cnode_queue_end = queue_end->cast<CNodePtr>();
    auto filter_res = filter(cnode_queue_end);
    if (!filter_res.first) {
      return queue_end;
    }
    anf_queue.push(cnode_queue_end->input(filter_res.second));
  }
  return node;
}

bool IsAlignShape(int64_t shape_value, int64_t algin_size) { return shape_value % algin_size == 0; }

bool IsPadding(const ShapeVector &shape_a, const ShapeVector &shape_b, bool transpose_a, bool transpose_b) {
  if (shape_a.size() < 2 || shape_b.size() < 2) {
    return false;
  }
  auto reduce_value = transpose_a ? shape_a[shape_a.size() - 2] : shape_a[shape_a.size() - 1];
  if (IsAlignShape(reduce_value, kAlignSize)) {
    return false;
  }
  if (transpose_a && !transpose_b) {
    return false;
  }
  if (reduce_value > 4096 || reduce_value < 1024) {
    return false;
  }
  return true;
}

bool is_need_transpose(const ShapeVector &m_shape) {
  return !IsAlignShape(m_shape[m_shape.size() - 1], kAlignSize) &&
         IsAlignShape(m_shape[m_shape.size() - 2], kDstAlignSize) && m_shape[m_shape.size() - 1] < 16384;
}

CNodePtr CreatePadNode(const FuncGraphPtr &graph, const AnfNodePtr &input,
                       const std::vector<std::vector<int64_t>> &paddings, const ShapeVector &shape, TypeId dtype) {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(input);
  std::vector<AnfNodePtr> pad_inputs = {NewValueNode(std::make_shared<Primitive>(kPadOpName)), input};
  auto pad = NewCNode(pad_inputs, graph);

  common::AnfAlgo::SetOutputInferTypeAndShape({dtype}, {shape}, pad.get());
  common::AnfAlgo::SetNodeAttr(kAttrPaddings, MakeValue(paddings), pad);
  common::AnfAlgo::SetNodeAttr(kAttrInputNames, MakeValue(std::vector<std::string>{"x"}), pad);
  return pad;
}

void InsertPaddingNode(const FuncGraphPtr &graph, const CNodePtr &matmul_cnode, bool transpose_a, bool transpose_b) {
  auto matmul_input_a = matmul_cnode->input(1);
  auto matmul_input_b = matmul_cnode->input(2);
  auto matmul_input_a_dtype = common::AnfAlgo::GetOutputInferDataType(matmul_input_a, 0);
  auto matmul_input_a_shape = common::AnfAlgo::GetOutputInferShape(matmul_input_a, 0);
  auto matmul_input_b_dtype = common::AnfAlgo::GetOutputInferDataType(matmul_input_b, 0);
  auto matmul_input_b_shape = common::AnfAlgo::GetOutputInferShape(matmul_input_b, 0);
  // compute align size
  auto reduce_dim_a = transpose_a ? matmul_input_a_shape.size() - 2 : matmul_input_a_shape.size() - 1;
  auto reduce_value = matmul_input_a_shape[reduce_dim_a];
  auto padding_size = kDstAlignSize - reduce_value % kDstAlignSize;
  auto padding_a_shape = matmul_input_a_shape;
  padding_a_shape[reduce_dim_a] = padding_size + reduce_value;
  std::vector<std::vector<int64_t>> paddings_a(matmul_input_a_shape.size(), {0, 0});
  paddings_a[reduce_dim_a][1] = padding_size;
  auto reduce_dim_b = transpose_b ? 1 : 0;
  std::vector<std::vector<int64_t>> paddings_b(matmul_input_b_shape.size(), {0, 0});
  paddings_b[reduce_dim_b][1] = padding_size;
  auto padding_b_shape = matmul_input_b_shape;
  padding_b_shape[reduce_dim_b] = padding_size + reduce_value;
  auto pad_a_node = CreatePadNode(graph, matmul_input_a, paddings_a, padding_a_shape, matmul_input_a_dtype);
  auto pad_b_node = CreatePadNode(graph, matmul_input_b, paddings_b, padding_b_shape, matmul_input_b_dtype);
  auto manager = graph->manager();
  manager->SetEdge(matmul_cnode, 1, pad_a_node);
  manager->SetEdge(matmul_cnode, 2, pad_b_node);
  if (!matmul_cnode->HasPrimalAttr(kPrimalAttrForwardUniqueId)) {
    return;
  }
  auto matmul_real_input_a = GetInputNodeWithFilter(matmul_input_a, [&](const CNodePtr &cnode) {
    bool filter = IsPrimitiveCNode(cnode, prim::kPrimAllGather) || IsPrimitiveCNode(cnode, prim::kPrimLoad) ||
                  IsPrimitiveCNode(cnode, prim::kPrimDepend);
    return std::make_pair(filter, 1);
  });
  auto matmul_real_input_b = GetInputNodeWithFilter(matmul_input_b, [&](const CNodePtr &cnode) {
    bool filter = IsPrimitiveCNode(cnode, prim::kPrimAllGather) || IsPrimitiveCNode(cnode, prim::kPrimLoad) ||
                  IsPrimitiveCNode(cnode, prim::kPrimDepend);
    return std::make_pair(filter, 1);
  });
  if (matmul_real_input_a->isa<Parameter>()) {
    // matmul_input_b -> depend1 -> pada
    std::vector<AnfNodePtr> depend1_inputs{NewValueNode(prim::kPrimDepend), matmul_input_a, matmul_input_b};
    auto depend_node1 = graph->NewCNode(depend1_inputs);
    depend_node1->set_abstract(matmul_input_a->abstract()->Clone());
    depend_node1->AddAttr("pad_depend", MakeValue(true));
    manager->SetEdge(pad_a_node, 1, depend_node1);
  } else if (matmul_real_input_b->isa<Parameter>()) {
    // matmul_input_a -> depend2 -> padb
    std::vector<AnfNodePtr> depend2_inputs{NewValueNode(prim::kPrimDepend), matmul_input_b, matmul_input_a};
    auto depend_node2 = graph->NewCNode(depend2_inputs);
    depend_node2->set_abstract(matmul_input_b->abstract()->Clone());
    depend_node2->AddAttr("pad_depend", MakeValue(true));
    manager->SetEdge(pad_b_node, 1, depend_node2);
  }
}

void InsertTranspose(const FuncGraphPtr &graph, const CNodePtr &matmul_cnode, const std::vector<int64_t> &perms,
                     size_t input_index) {
  auto perm_value = std::make_shared<tensor::Tensor>(perms, kInt64);
  auto perm_node = NewValueNode(perm_value);
  auto value_abstract = perm_value->ToAbstract();
  perm_node->set_abstract(value_abstract);
  std::vector<AnfNodePtr> transpose_inputs = {NewValueNode(std::make_shared<Primitive>(kTransposeOpName)),
                                              matmul_cnode->input(input_index), perm_node};
  auto input_dtype = common::AnfAlgo::GetOutputInferDataType(matmul_cnode->input(input_index), 0);
  auto input_shape = common::AnfAlgo::GetOutputInferShape(matmul_cnode->input(input_index), 0);
  auto new_shape = input_shape;
  if (input_shape.size() != perms.size()) {
    return;
  }
  for (size_t i = 0; i < new_shape.size(); ++i) {
    new_shape[i] = input_shape[size_t(perms[i])];
  }
  auto transpose_cnode = NewCNode(transpose_inputs, graph);
  common::AnfAlgo::SetOutputInferTypeAndShape({input_dtype}, {new_shape}, transpose_cnode.get());
  auto manager = graph->manager();

  // insert add(x, 0)
  auto add_type = transpose_cnode->abstract()->BuildType();
  auto add_value = std::make_shared<tensor::Tensor>(0, add_type);
  if (add_type->isa<TensorType>()) {
    auto tensor_type = add_type->cast<TensorTypePtr>();
    add_value = std::make_shared<tensor::Tensor>(0, tensor_type->element());
  }
  auto add_scalar_node = NewValueNode(add_value);
  auto add_scalar_node_abstract = add_value->ToAbstract();
  add_scalar_node->set_abstract(add_scalar_node_abstract);
  std::vector<AnfNodePtr> add_inputs = {NewValueNode(std::make_shared<Primitive>(kAddOpName)), transpose_cnode,
                                        add_scalar_node};
  auto add_cnode = NewCNode(add_inputs, graph);
  common::AnfAlgo::SetOutputInferTypeAndShape({input_dtype}, {new_shape}, add_cnode.get());
  manager->SetEdge(matmul_cnode, input_index, add_cnode);
}

std::vector<int64_t> DefaultPerm(size_t size) {
  std::vector<int64_t> perm;
  for (size_t i = 0; i < size; ++i) {
    perm.push_back(i);
  }
  return perm;
}
}  // namespace

bool MatmulAlign::Run(const FuncGraphPtr &func_graph) {
  bool enable_pass = common::GetEnv("ENABLE_MATMUL_ALIGN") == "1";
  if (!enable_pass) {
    return false;
  }

  MS_EXCEPTION_IF_NULL(func_graph);
  std::vector<AnfNodePtr> genmasks;
  bool changed = false;
  auto manager = func_graph->manager();
  MS_EXCEPTION_IF_NULL(manager);
  std::vector<AnfNodePtr> node_list = TopoSort(func_graph->get_return());

  for (auto &node : node_list) {
    MS_EXCEPTION_IF_NULL(node);
    if (!IsPrimitiveCNode(node, prim::kPrimMatMul) && !IsPrimitiveCNode(node, prim::kPrimMatMulV2)) {
      continue;
    }
    auto matmul_cnode = node->cast<CNodePtr>();
    auto transpose_a = common::AnfAlgo::GetNodeAttr<bool>(matmul_cnode, kTransposeA);
    auto transpose_b = common::AnfAlgo::GetNodeAttr<bool>(matmul_cnode, kTransposeB);
    if (matmul_cnode->size() != 3) {
      continue;
    }
    auto input_node_a = matmul_cnode->input(1);
    auto input_node_b = matmul_cnode->input(2);
    auto input_node_a_shape_element = GetNodeShape(input_node_a);
    auto input_node_b_shape_element = GetNodeShape(input_node_b);
    bool do_padding = IsPadding(input_node_a_shape_element, input_node_b_shape_element, transpose_a, transpose_b);
    if (do_padding) {
      // process padding
      MS_LOG(INFO) << "matmul:" << matmul_cnode->fullname_with_scope() << " do padding";
      InsertPaddingNode(func_graph, matmul_cnode, transpose_a, transpose_b);
      changed = true;
      continue;
    }
    if (is_need_transpose(input_node_a_shape_element)) {
      // insert transpose node for input_a
      auto perms_a = DefaultPerm(input_node_a_shape_element.size());
      auto last_dim = perms_a[perms_a.size() - 1];
      perms_a[perms_a.size() - 1] = perms_a[perms_a.size() - 2];
      perms_a[perms_a.size() - 2] = last_dim;
      MS_LOG(INFO) << "matmul:" << matmul_cnode->fullname_with_scope() << " do transpose a, perm:" << perms_a;
      InsertTranspose(func_graph, matmul_cnode, perms_a, 1);
      common::AnfAlgo::SetNodeAttr(kTransposeA, MakeValue<bool>(!transpose_a), matmul_cnode);
      common::AnfAlgo::SetNodeAttr("transpose_x1", MakeValue<bool>(!transpose_a), matmul_cnode);
      changed = true;
    }
    if (is_need_transpose(input_node_b_shape_element)) {
      // insert transpose node for input_b
      auto perms_b = DefaultPerm(input_node_b_shape_element.size());
      auto first_dim = perms_b[0];
      perms_b[0] = perms_b[1];
      perms_b[1] = first_dim;
      MS_LOG(INFO) << "matmul:" << matmul_cnode->fullname_with_scope() << " do transpose b, perm:" << perms_b;
      InsertTranspose(func_graph, matmul_cnode, perms_b, 2);
      common::AnfAlgo::SetNodeAttr(kTransposeB, MakeValue<bool>(!transpose_b), matmul_cnode);
      common::AnfAlgo::SetNodeAttr("transpose_x2", MakeValue<bool>(!transpose_b), matmul_cnode);
      changed = true;
    }
  }
  return changed;
}
}  // namespace opt
}  // namespace mindspore
