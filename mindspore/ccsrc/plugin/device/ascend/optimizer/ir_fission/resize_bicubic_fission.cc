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
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "ops/image_ops.h"
#include "plugin/device/ascend/optimizer/ascend_helper.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kVALUE_1 = 1;
constexpr size_t kVALUE_2 = 2;
constexpr size_t kResizeBicubicInputNum = 2;
}  // namespace

const BaseRef ResizeBicubicFission::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  auto resize_bicubic_prim = std::make_shared<Primitive>(prim::kPrimResizeBicubic->name());
  return VectorRef({resize_bicubic_prim, Xs});
}

const AnfNodePtr ResizeBicubicFission::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                               const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto resize_bicubic = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(resize_bicubic);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);

  if (common::AnfAlgo::IsDynamicShape(node)) {
    return nullptr;
  }

  if (resize_bicubic->size() != kResizeBicubicInputNum + 1) {
    MS_LOG(INFO) << "The node " << resize_bicubic->DebugString() << " is not equal to " << kResizeBicubicInputNum
                 << "inputs";
    return nullptr;
  }

  if (!common::AnfAlgo::HasNodeAttr("align_corners", resize_bicubic)) {
    MS_LOG(EXCEPTION) << "ResizeBicubic need to set align_corners attribute.";
  }

  auto align_corners = common::AnfAlgo::GetNodeAttr<bool>(resize_bicubic, kAttrAlignCorners);
  auto half_pixel_centers = common::AnfAlgo::GetNodeAttr<bool>(resize_bicubic, kAttrHalfPixelCenters);

  auto out_shape = common::AnfAlgo::GetOutputInferShape(node, 0);
  std::vector<int64_t> size_value = {out_shape[kIndex2], out_shape[kIndex3]};

  const auto ori_inputs = resize_bicubic->inputs();
  std::vector<AnfNodePtr> resize_d_inputs = {NewValueNode(std::make_shared<Primitive>(kResizeDOpName))};
  (void)resize_d_inputs.insert(resize_d_inputs.end(), ori_inputs.begin() + kVALUE_1, ori_inputs.begin() + kVALUE_2);
  auto resize_d = func_graph->NewCNode(resize_d_inputs);
  MS_EXCEPTION_IF_NULL(resize_d);

  resize_d->set_abstract(resize_bicubic->abstract());
  resize_d->set_scope(resize_bicubic->scope());

  // Set ResizeD attr
  auto x_shape = common::AnfAlgo::GetOutputInferShape(ori_inputs[kDim1], 0);
  std::vector<float> scales = {0., 0.};
  // scales[kDim0] = static_cast<float>(x_shape[kDim2]) / static_cast<float>(size_value[kDim0]);
  // scales[kDim1] = static_cast<float>(x_shape[kDim3]) / static_cast<float>(size_value[kDim1]);
  common::AnfAlgo::SetNodeAttr("sizes", MakeValue(size_value), resize_d);
  common::AnfAlgo::SetNodeAttr("scales", MakeValue(scales), resize_d);
  common::AnfAlgo::SetNodeAttr("mode", MakeValue("cubic"), resize_d);
  float cubic_coeff_a = -0.75f;
  if (align_corners && !half_pixel_centers) {
    common::AnfAlgo::SetNodeAttr("coordinate_transformation_mode", MakeValue("align_corners"), resize_d);
  } else if (!align_corners && half_pixel_centers) {
    common::AnfAlgo::SetNodeAttr("coordinate_transformation_mode", MakeValue("half_pixel"), resize_d);
  } else if (!align_corners && !half_pixel_centers) {
    common::AnfAlgo::SetNodeAttr("coordinate_transformation_mode", MakeValue("asymmetric"), resize_d);
  } else {
    MS_EXCEPTION(ValueError) << "The half_pixel_centers must be false when align_corners is true "
                             << ", but half_pixel_centers got True";
  }
  common::AnfAlgo::SetNodeAttr("cubic_coeff_a", MakeValue<float>(cubic_coeff_a), resize_d);

  return resize_d;
}

const BaseRef ResizeBicubicGradFission::DefinePattern() const {
  VarPtr Xs = std::make_shared<SeqVar>();
  auto resize_bicubic_grad_prim = std::make_shared<Primitive>(prim::kPrimResizeBicubicGrad->name());
  return VectorRef({resize_bicubic_grad_prim, Xs});
}

const AnfNodePtr ResizeBicubicGradFission::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                   const EquivPtr &) const {
  MS_EXCEPTION_IF_NULL(func_graph);
  MS_EXCEPTION_IF_NULL(node);
  auto resize_bicubic_grad = node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(resize_bicubic_grad);
  auto kernel_graph = func_graph->cast<KernelGraphPtr>();
  MS_EXCEPTION_IF_NULL(kernel_graph);

  if (resize_bicubic_grad->size() != kResizeBicubicInputNum + 1) {
    MS_LOG(INFO) << "The node " << resize_bicubic_grad->DebugString() << " is not equal to " << kResizeBicubicInputNum
                 << "inputs";
    return nullptr;
  }

  if (!common::AnfAlgo::HasNodeAttr("align_corners", resize_bicubic_grad)) {
    MS_LOG(EXCEPTION) << "ResizeBicubicGrad need to set align_corners attribute.";
  }

  auto align_corners = common::AnfAlgo::GetNodeAttr<bool>(resize_bicubic_grad, kAttrAlignCorners);
  auto half_pixel_centers = common::AnfAlgo::GetNodeAttr<bool>(resize_bicubic_grad, kAttrHalfPixelCenters);

  auto origin_shape = common::AnfAlgo::GetPrevNodeOutputInferShape(node, kIndex1);

  std::vector<AnfNodePtr> resize_grad_d_inputs = {NewValueNode(std::make_shared<Primitive>(kResizeGradDOpName))};
  (void)resize_grad_d_inputs.insert(resize_grad_d_inputs.end(), resize_bicubic_grad->inputs().begin() + 1,
                                    resize_bicubic_grad->inputs().end() - 1);
  auto resize_grad_d = func_graph->NewCNode(resize_grad_d_inputs);
  MS_EXCEPTION_IF_NULL(resize_grad_d);

  resize_grad_d->set_abstract(resize_bicubic_grad->abstract());
  resize_grad_d->set_scope(resize_bicubic_grad->scope());

  std::vector<float> scales = {0., 0.};
  common::AnfAlgo::SetNodeAttr("scales", MakeValue(scales), resize_grad_d);
  common::AnfAlgo::SetNodeAttr("original_size", MakeValue(origin_shape), resize_grad_d);
  common::AnfAlgo::SetNodeAttr("mode", MakeValue("cubic"), resize_grad_d);
  float cubic_coeff_a;
  if (align_corners && !half_pixel_centers) {
    common::AnfAlgo::SetNodeAttr("coordinate_transformation_mode", MakeValue("align_corners"), resize_grad_d);
    cubic_coeff_a = -0.75f;
  } else if (!align_corners && half_pixel_centers) {
    common::AnfAlgo::SetNodeAttr("coordinate_transformation_mode", MakeValue("half_pixel"), resize_grad_d);
    cubic_coeff_a = -0.5f;
  } else if (!align_corners && !half_pixel_centers) {
    common::AnfAlgo::SetNodeAttr("coordinate_transformation_mode", MakeValue("asymmetric"), resize_grad_d);
    cubic_coeff_a = -0.75f;
  } else {
    MS_EXCEPTION(ValueError) << "The half_pixel_centers must be false when align_corners is true "
                             << ", but half_pixel_centers got True";
  }
  common::AnfAlgo::SetNodeAttr("cubic_coeff_a", MakeValue<float>(cubic_coeff_a), resize_grad_d);

  return resize_grad_d;
}
}  // namespace opt
}  // namespace mindspore
