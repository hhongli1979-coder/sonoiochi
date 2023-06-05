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
#include "plugin/device/ascend/optimizer/ir_fission/resize_bicubic_fission.h"
#include <memory>
#include <vector>
#include "plugin/device/ascend/optimizer/ascend_helper.h"
#include "backend/common/optimizer/helper.h"

namespace mindspore {
namespace opt {
const BaseRef ResizeBicubicFission::DefinePattern() const {
  VarPtr x = std::make_shared<Var>();
  return VectorRef({prim::kPrimResizeBicubic, x});
}

const AnfNodePtr ResizeBicubicFission::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                               const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto resize_bicubic = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(resize_bicubic);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);

  // process output_size
  if (!common::AnfAlgo::HasNodeAttr("sizes", resize_bicubic)) {
    MS_LOG(EXCEPTION) << "ResizeBicubic need to set sizes attribute.";
  }
  if (!common::AnfAlgo::HasNodeAttr("scales", resize_bicubic)) {
    MS_LOG(EXCEPTION) << "ResizeBicubic need to set scales attribute.";
  }
  std::vector<AnfNodePtr> resize_d_inputs = {NewValueNode(std::make_shared<Primitive>(kResizeDOpName))};
  (void)resize_d_inputs.insert(resize_d_inputs.end(), resize_bicubic->inputs().begin() + 1,
                               resize_bicubic->inputs().end());
  auto resize_d = NewCNode(resize_d_inputs, kernel_graph);
  auto types = {common::AnfAlgo::GetOutputInferDataType(resize_bicubic, 0)};
  auto shapes = {common::AnfAlgo::GetOutputDetailShape(resize_bicubic, 0)};
  common::AnfAlgo::SetOutputTypeAndDetailShape(types, shapes, resize_d.get());
  resize_d->set_scope(resize_bicubic->scope());
  common::AnfAlgo::SetNodeAttr("mode", MakeValue("cubic"), resize_d);
  common::AnfAlgo::CopyNodeAttr("sizes", resize_bicubic, resize_d);
  common::AnfAlgo::CopyNodeAttr("scales", resize_bicubic, resize_d);

  return resize_d;
}
}  // namespace opt
}  // namespace mindspore
