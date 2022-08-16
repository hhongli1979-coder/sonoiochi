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
#include <unordered_map>
#include <string>

#include "frontend/optimizer/irpass/sparse_process.h"

namespace mindspore {
namespace opt {
namespace irpass {
AnfNodePtr SparseProcess::operator()(const OptimizerPtr &, const AnfNodePtr &node) {
  PatternNode x, y, z, k, sparse;
  MATCH_REPLACE(node, PPrimitive(prim::kPrimMakeRowTensor, x, y, z), PPrimitive(prim::kPrimMakeTuple, x, y, z));
  MATCH_REPLACE(node, PPrimitive(prim::kPrimMakeCOOTensor, x, y, z), PPrimitive(prim::kPrimMakeTuple, x, y, z));
  MATCH_REPLACE(node, PPrimitive(prim::kPrimMakeCSRTensor, x, y, z, k), PPrimitive(prim::kPrimMakeTuple, x, y, z, k));

  static std::unordered_map<std::string, int64_t> sparse_attr_map = {
    {prim::kCSRTensorGetIndptr, 0},     {prim::kCSRTensorGetIndices, 1}, {prim::kCSRTensorGetValues, 2},
    {prim::kCSRTensorGetDenseShape, 3}, {prim::kCOOTensorGetIndices, 0}, {prim::kCOOTensorGetValues, 1},
    {prim::kCOOTensorGetDenseShapes, 2}};

  auto covnerter = [&node]() -> AnfNodePtr {
    MS_EXCEPTION_IF_NULL(node);
    auto cnode = node->cast<CNodePtr>();
    if (cnode != nullptr) {
      auto prim = GetValueNode<PrimitivePtr>(cnode->inputs()[0]);
      MS_EXCEPTION_IF_NULL(prim);
      std::string name = prim->name();
      auto sparse = cnode->inputs()[1];
      MS_EXCEPTION_IF_NULL(node->func_graph());
      auto new_node = node->func_graph()->NewCNode(
        {NewValueNode(prim::kPrimTupleGetItem), sparse, NewValueNode(sparse_attr_map[name])});
      new_node->set_abstract(node->abstract());
      if (sparse->abstract() == nullptr && sparse->isa<ValueNode>()) {
        MS_LOG(INFO) << "sparse->abstract() is nullptr and sparse is a valuenode, use its value->ToAbstract() instead.";
        MS_EXCEPTION_IF_NULL(dyn_cast<ValueNode>(sparse)->value());
        new_node->inputs()[1]->set_abstract(dyn_cast<ValueNode>(sparse)->value()->ToAbstract());
      }
      return new_node;
    }
    return nullptr;
  };
  MATCH_REPLACE_LAMBDA(node, PPrimitive(prim::kPrimCSRTensorGetIndptr, sparse), covnerter);
  MATCH_REPLACE_LAMBDA(node, PPrimitive(prim::kPrimCSRTensorGetIndices, sparse), covnerter);
  MATCH_REPLACE_LAMBDA(node, PPrimitive(prim::kPrimCSRTensorGetValues, sparse), covnerter);
  MATCH_REPLACE_LAMBDA(node, PPrimitive(prim::kPrimCSRTensorGetDenseShape, sparse), covnerter);
  MATCH_REPLACE_LAMBDA(node, PPrimitive(prim::kPrimCOOTensorGetIndices, sparse), covnerter);
  MATCH_REPLACE_LAMBDA(node, PPrimitive(prim::kPrimCOOTensorGetValues, sparse), covnerter);
  MATCH_REPLACE_LAMBDA(node, PPrimitive(prim::kPrimCOOTensorGetDenseShape, sparse), covnerter);
  return nullptr;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
