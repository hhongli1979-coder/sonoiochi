/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "backend/common/graph_kernel/stridedslice_and_grad_to_reshape.h"

#include <algorithm>
#include <vector>

#include "ir/graph_utils.h"
#include "mindspore/core/ops/math_ops.h"
#include "include/backend/anf_runtime_algorithm.h"
#include "backend/common/graph_kernel/graph_kernel_helper.h"
#include "backend/common/graph_kernel/core/graph_kernel_callback.h"
#include "include/backend/optimizer/helper.h"
#include "kernel/graph_kernel_info.h"
#include "mindspore/core/ops/array_ops.h"

namespace mindspore::graphkernel {
bool IsStridedSliceNode(const AnfNodePtr &node) { return IsPrimitiveCNode(node, prim::kPrimStridedSlice); }
bool IsStridedSliceGradNode(const AnfNodePtr &node) { return IsPrimitiveCNode(node, prim::kPrimStridedSliceGrad); }

bool IsRepalceReshape(const ShapeVector &inp_shape, const ShapeVector &out_shape, const ShapeVector &attrs_val) {
  if (inp_shape.size() != out_shape.size()) {
    return false;
  }
  for (size_t idx = 0; idx < inp_shape.size(); ++idx) {
    if (inp_shape[idx] != out_shape[idx]) {
      return false;
    }
  }
  if (attrs_val[0] != 0 || attrs_val[1] != 0 || attrs_val[2] != 0 || attrs_val[3] != 0) {
    return false;
  }
  size_t shrink_axis_mask = LongToSize(attrs_val[4]);
  for (size_t i = 0; i < inp_shape.size(); i++) {
    if (((shrink_axis_mask >> i) & 1) != 0 && inp_shape[i] != 1) {
      return false;
    }
  }
  return true;
}
std::vector<int64_t> GetStridedSliceAttr(const CNodePtr &cnode) {
  std::vector<int64_t> attr_val;
  if (cnode->size() == 10) {
    auto begin_mask = GetValue<int64_t>(cnode->input(5)->cast<ValueNodePtr>()->value());
    auto end_mask = GetValue<int64_t>(cnode->input(6)->cast<ValueNodePtr>()->value());
    auto ellipsis_mask = GetValue<int64_t>(cnode->input(7)->cast<ValueNodePtr>()->value());
    auto new_axis_mask = GetValue<int64_t>(cnode->input(8)->cast<ValueNodePtr>()->value());
    auto shrink_axis_mask = GetValue<int64_t>(cnode->input(9)->cast<ValueNodePtr>()->value());
    attr_val = {begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask};
  }
  return attr_val;
}
std::vector<int64_t> GetStridedSliceGradAttr(const CNodePtr &cnode) {
  auto prim = GetCNodePrimitive(cnode);
  std::vector<int64_t> attr_val;
  if (prim->HasAttr(kAttrBeginMask) && prim->HasAttr(kAttrEndMask) && prim->HasAttr(kAttrEllipsisMask) &&
      prim->HasAttr(kAttrNewAxisMask) && prim->HasAttr(kAttrShrinkAxisMask)) {
    auto begin_mask = GetValue<int64_t>(prim->GetAttr(kAttrBeginMask));
    auto end_mask = GetValue<int64_t>(prim->GetAttr(kAttrEndMask));
    auto ellipsis_mask = GetValue<int64_t>(prim->GetAttr(kAttrEllipsisMask));
    auto new_axis_mask = GetValue<int64_t>(prim->GetAttr(kAttrNewAxisMask));
    auto shrink_axis_mask = GetValue<int64_t>(prim->GetAttr(kAttrShrinkAxisMask));
    attr_val = {begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask};
  }
  return attr_val;
}
bool StridedSliceToReshape::Run(const FuncGraphPtr &func_graph) {
  auto mng = func_graph->manager();
  MS_EXCEPTION_IF_NULL(mng);
  auto cb = Callback::Instance();
  MS_EXCEPTION_IF_NULL(cb);
  auto nodes = TopoSort(func_graph->get_return());
  for (const auto &node : nodes) {
    bool is_stridedslice = IsStridedSliceNode(node);
    bool is_stridedslice_grad = IsStridedSliceGradNode(node);
    if (!is_stridedslice && !is_stridedslice_grad) {
      continue;
    }
    auto orig_cnode = node->cast<CNodePtr>();
    std::vector<int64_t> attrs_val;
    if (is_stridedslice) {
      attrs_val = GetStridedSliceAttr(orig_cnode);
    } else {
      attrs_val = GetStridedSliceGradAttr(orig_cnode);
    }
    if (cb->IsUseDeviceInfo() && cb->GetOutputFormat(node, 0) != kOpFormat_DEFAULT) {
      continue;
    }
    auto inp_shape = cb->GetInputShape(node, 0);
    auto out_shape = cb->GetOutputShape(node, 0);
    if (attrs_val.size() != 5 || !IsRepalceReshape(inp_shape, out_shape, attrs_val)) {
      continue;
    }
    auto shape_node = opt::CreateValueNodeWithKernelInfo(func_graph, MakeValue(out_shape));
    auto resshape_node = func_graph->NewCNode(
      {NewValueNode(std::make_shared<Primitive>(prim::kPrimReshape->name())), orig_cnode->input(1), shape_node});
    resshape_node->set_abstract(node->abstract()->Clone());
    if (cb->IsUseDeviceInfo()) {
      // set build info for reshape node
      auto kernel_info_setter = GraphKernelInfoManager::Instance().GetGraphKernelInfo(cb->GetTargetFromContext());
      MS_EXCEPTION_IF_NULL(kernel_info_setter);
      kernel_info_setter->SetKernelInfo(resshape_node, KernelType::UNKNOWN_KERNEL_TYPE);
    }
    (void)mng->Replace(node, resshape_node);
  }
  return true;
}
}  // namespace mindspore::graphkernel
