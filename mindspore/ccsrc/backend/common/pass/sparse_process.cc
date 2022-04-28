/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <vector>
#include <memory>
#include "backend/common/pass/sparse_process.h"
#include "ir/anf.h"
#include "include/common/utils/convert_utils.h"
#include "utils/anf_utils.h"
#include "backend/common/optimizer/helper.h"
#include "include/common/utils/anfalgo.h"

namespace mindspore {
namespace opt {
using CSRTensor = mindspore::tensor::CSRTensor;
using CSRTensorPtr = mindspore::tensor::CSRTensorPtr;

constexpr auto kCSRValueNodeNum = 2;
constexpr auto kSparseAttrIndex = 1;

// Convert CSRTensor Parameter or ValueNode to Tuple by setting its abstract.
void AbstractSparseToAbstractTuple(const AnfNodePtr &sparse) {
  MS_EXCEPTION_IF_NULL(sparse);
  if (!(sparse->isa<Parameter>() || sparse->isa<ValueNode>())) {
    return;
  }
  auto param_abs = sparse->abstract();
  MS_EXCEPTION_IF_NULL(param_abs);
  if (param_abs->isa<abstract::AbstractCSRTensor>()) {
    auto abs_sparse = param_abs->cast<abstract::AbstractCSRTensorPtr>();
    std::vector<AbstractBasePtr> abstract_list{abs_sparse->indptr(), abs_sparse->indices(), abs_sparse->values(),
                                               abs_sparse->dense_shape()};
    auto abs_tuple = std::make_shared<abstract::AbstractTuple>(abstract_list);
    abs_tuple->set_type(abs_tuple->BuildType());
    sparse->set_abstract(abs_tuple);
  } else if (param_abs->isa<abstract::AbstractCOOTensor>()) {
    auto abs_sparse = param_abs->cast<abstract::AbstractCOOTensorPtr>();
    std::vector<AbstractBasePtr> abstract_list{abs_sparse->indices(), abs_sparse->values(), abs_sparse->dense_shape()};
    auto abs_tuple = std::make_shared<abstract::AbstractTuple>(abstract_list);
    abs_tuple->set_type(abs_tuple->BuildType());
    sparse->set_abstract(abs_tuple);
  }
}

std::vector<AbstractBasePtr> GetAbstractList(const AnfNodePtr &node, const PrimitivePtr &prim) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(prim);
  std::string prim_name = prim->name();
  if (prim_name == prim::kPrimMakeCSRTensor->name()) {
    auto abs_sparse = dyn_cast<abstract::AbstractCSRTensor>(node->abstract());
    MS_EXCEPTION_IF_NULL(abs_sparse);
    return {abs_sparse->indptr(), abs_sparse->indices(), abs_sparse->values(), abs_sparse->dense_shape()};
  } else if (prim_name == prim::kPrimMakeCOOTensor->name()) {
    auto abs_sparse = dyn_cast<abstract::AbstractCOOTensor>(node->abstract());
    MS_EXCEPTION_IF_NULL(abs_sparse);
    return {abs_sparse->indices(), abs_sparse->values(), abs_sparse->dense_shape()};
  }
  return {};
}

CNodePtr ConvertMakeSparseToMakeTuple(const AnfNodePtr &node, const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(kernel_graph);
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  std::vector<AnfNodePtr> inputs;
  inputs.emplace_back(NewValueNode(prim::kPrimMakeTuple));
  (void)inputs.insert(inputs.end(), cnode->inputs().begin() + 1, cnode->inputs().end());

  auto new_node = NewCNode(inputs, cnode->func_graph());
  std::vector<AbstractBasePtr> abstract_list = GetAbstractList(node, common::AnfAlgo::GetCNodePrimitive(cnode));
  auto abs_res = std::make_shared<abstract::AbstractTuple>(abstract_list);
  new_node->set_abstract(abs_res);
  new_node->set_scope(cnode->scope());
  if (kernel_graph != nullptr) {
    kernel_graph->FrontBackendlMapUpdate(cnode, new_node);
  }
  return new_node;
}

CNodePtr ConvertSparseGetAttrToTupleGetItem(int64_t index, const AnfNodePtr &node, const KernelGraphPtr &kernel_graph) {
  MS_EXCEPTION_IF_NULL(node);
  MS_EXCEPTION_IF_NULL(kernel_graph);
  CNodePtr cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);

  const auto &inputs = cnode->inputs();
  if (inputs.size() <= kSparseAttrIndex) {
    MS_LOG(EXCEPTION) << "For SparseGetAttr, CNode must have 2 inputs (Prim, Sparse)";
  }
  AbstractSparseToAbstractTuple(inputs[kSparseAttrIndex]);
  auto index_node = NewValueNode(index);
  AbstractBasePtr index_abs = std::make_shared<abstract::AbstractScalar>(std::make_shared<Int64Imm>(index));
  index_node->set_abstract(index_abs);
  auto new_node =
    NewCNode({NewValueNode(prim::kPrimTupleGetItem), inputs[kSparseAttrIndex], index_node}, cnode->func_graph());
  new_node->set_abstract(node->abstract());
  if (kernel_graph != nullptr) {
    kernel_graph->FrontBackendlMapUpdate(cnode, new_node);
  }
  return new_node;
}

const AnfNodePtr SparseProcess::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                        const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  if (node == nullptr || !node->isa<CNode>() || !AnfUtils::IsRealKernel(node)) {
    return nullptr;
  }
  auto cnode = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cnode);
  auto prim = common::AnfAlgo::GetCNodePrimitive(cnode);
  MS_EXCEPTION_IF_NULL(prim);
  std::string prim_name = prim->name();
  auto kernel_graph = func_graph->cast<std::shared_ptr<session::KernelGraph>>();
  if (make_sparse_set.find(prim_name) != make_sparse_set.end()) {
    return ConvertMakeSparseToMakeTuple(node, kernel_graph);
  } else if (sparse_attr_map.find(prim_name) != sparse_attr_map.end()) {
    return ConvertSparseGetAttrToTupleGetItem(sparse_attr_map.at(prim_name), node, kernel_graph);
  }
  return nullptr;
}
}  // namespace opt
}  // namespace mindspore
