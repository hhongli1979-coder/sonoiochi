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
#define USE_DEPRECATED_API
#include "tools/optimizer/fusion/mul_add_fusion_dynamic.h"
#include <memory>
#include <utility>
#include "tools/optimizer/fusion/mul_add_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops/fusion/scale_fusion.h"
#include "nnacl/op_base.h"

namespace mindspore {
namespace opt {
bool MulAddFusionDynamic::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  if (quant_type_ != 0) {
    return true;
  }
  auto ret = preprocessor_.Run(func_graph);
  if (ret == lite::RET_NOT_SUPPORT) {
    return true;
  }
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "Do mul-add fusion for dynamic-shape failed.";
    return false;
  }
  auto &shape_container = preprocessor_.GetShapeContainer();
  for (const auto &info : shape_container) {
    if (!utils::isa<CNode>(info.first)) {
      continue;
    }
    if (!CheckPrimitiveType(info.first, prim::kPrimAddFusion)) {
      continue;
    }
    if (DoFusion(func_graph, info.first->cast<CNodePtr>()) != lite::RET_OK) {
      MS_LOG(ERROR) << "Do mul-add fusion for dynamic-shape failed, node name is " << info.first->fullname_with_scope();
      return false;
    }
  }
  return true;
}

int MulAddFusionDynamic::DoFusion(const FuncGraphPtr &func_graph, const CNodePtr &add) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  if (!CheckCanBeFused(func_graph, add)) {
    return false;
  }
  if (exchange_) {
    std::swap(src_, scale_);
  }
  auto scale = std::make_shared<ops::ScaleFusion>();
  MS_CHECK_TRUE_MSG(scale != nullptr, lite::RET_ERROR, "Scale create failed.");
  scale->set_axis(axis_);
  scale->set_activation_type(scale_act_type_);
  auto scale_prim = scale->GetPrim();
  MS_CHECK_TRUE_MSG(scale_prim != nullptr, lite::RET_ERROR, "Scale create failed.");
  auto scale_op = func_graph->NewCNode(scale_prim, {src_, scale_, offset_});
  MS_CHECK_TRUE_MSG(scale_op != nullptr, lite::RET_ERROR, "Scale create failed.");
  scale_op->set_fullname_with_scope(add->fullname_with_scope());
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_MSG(manager != nullptr, lite::RET_ERROR, "manager is a nullptr.");
  if (!manager->Replace(add, scale_op)) {
    MS_LOG(ERROR) << "Replace old-node failed.";
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

bool MulAddFusionDynamic::CheckCanBeFused(const FuncGraphPtr &func_graph, const CNodePtr &add) {
  MS_ASSERT(func_graph != nullptr && cnode != nullptr);
  ActivationType act_type{NO_ACTIVATION};
  if (!CheckAddNode(add, &act_type)) {
    MS_LOG(DEBUG) << "Add doesn't meet basic condition, node name is " << add->fullname_with_scope();
    return false;
  }
  scale_act_type_ = act_type;
  size_t mul_index = 1;
  for (; mul_index < add->size(); ++mul_index) {
    if (CheckPrimitiveType(add->input(mul_index), prim::kPrimMulFusion)) {
      break;
    }
  }
  if (mul_index > static_cast<size_t>(kInputIndexTwo)) {
    MS_LOG(DEBUG) << "Current doesn't meet basic condition, node name is " << add->fullname_with_scope();
    return false;
  }
  auto mul_node = add->input(mul_index);
  if (!utils::isa<CNode>(mul_node) || !CheckPrimitiveType(mul_node, prim::kPrimMulFusion)) {
    return false;
  }
  auto mul_cnode = mul_node->cast<CNodePtr>();
  if (!CheckMulNode(func_graph, mul_cnode)) {
    MS_LOG(DEBUG) << "Mul doesn't meet basic condition, node name is " << mul_cnode->fullname_with_scope();
    return false;
  }
  if (!CheckInputs(func_graph, add, mul_cnode, kInputSizeThree - mul_index)) {
    return false;
  }
  return true;
}

bool MulAddFusionDynamic::CheckInputs(const FuncGraphPtr &func_graph, const CNodePtr &add, const CNodePtr &mul,
                                      size_t bias_index) {
  MS_ASSERT(func_graph != nullptr && add != nullptr && mul != nullptr);
  src_ = mul->input(1);
  scale_ = mul->input(kInputIndexTwo);
  offset_ = add->input(bias_index);
  if (utils::isa<CNode>(offset_)) {
    return false;
  }
  auto &shape_container = preprocessor_.GetShapeContainer();
  if (shape_container.find(mul) == shape_container.end()) {
    return false;
  }
  const auto &mul_inputs_shape = shape_container.at(mul).first;
  MS_CHECK_TRUE_RET(mul_inputs_shape.size() == C2NUM, false);
  const auto &src_shape = mul_inputs_shape[0];
  const auto &scale_shape = mul_inputs_shape[1];
  const auto &add_inputs_shape = shape_container.at(add).first;
  MS_CHECK_TRUE_RET(add_inputs_shape.size() == C2NUM, false);
  const auto &offset_shape = add_inputs_shape[bias_index - 1];
  if (!CheckShapes(src_shape, scale_shape, offset_shape)) {
    return false;
  }
  if (update_offset_shape_ != offset_shape) {
    if (IsMultiOutputTensors(func_graph, offset_)) {
      return false;
    }
    if (UpdateConstTensorShape(offset_, update_offset_shape_) != lite::RET_OK) {
      MS_LOG(ERROR) << "Update offset's shape failed.";
      return false;
    }
  }
  return true;
}

bool MulAddFusionDynamic::CheckShapes(const ShapeVector &src_shape, const ShapeVector &scale_shape,
                                      const ShapeVector &offset_shape) {
  axis_ = std::abs(static_cast<int>(src_shape.size() - scale_shape.size()));
  int src_i = static_cast<int>(src_shape.size()) - 1;
  int scale_i = static_cast<int>(scale_shape.size()) - 1;
  exchange_ = false;
  for (; src_i >= 0 && scale_i >= 0; --src_i, --scale_i) {
    if (src_shape[src_i] != scale_shape[scale_i]) {
      MS_CHECK_TRUE_RET(src_shape[src_i] >= 0 && scale_shape[scale_i] >= 0, false);
      if (src_shape[src_i] == 1) {
        exchange_ = true;
      }
      break;
    }
  }
  auto src_shape_bak = exchange_ ? scale_shape : src_shape;
  auto scale_shape_bak = exchange_ ? src_shape : scale_shape;
  MS_CHECK_TRUE_RET(src_shape_bak.size() >= scale_shape_bak.size(), false);
  MS_CHECK_TRUE_RET(offset_shape.size() <= src_shape_bak.size(), false);
  update_offset_shape_ = offset_shape;
  int rank_diff = static_cast<int>(offset_shape.size()) - static_cast<int>(scale_shape_bak.size());
  if (rank_diff > 0) {
    if (std::any_of(update_offset_shape_.begin(), update_offset_shape_.begin() + rank_diff,
                    [](int64_t val) { return val != 1; })) {
      return false;
    }
    update_offset_shape_ = ShapeVector(offset_shape.begin() + rank_diff, offset_shape.end());
  } else {
    update_offset_shape_.insert(update_offset_shape_.begin(), -rank_diff, 1);
  }
  int position_of_diff = 0;
  for (; position_of_diff < static_cast<int>(scale_shape_bak.size()); ++position_of_diff) {
    if (src_shape_bak[position_of_diff + axis_] != scale_shape_bak[position_of_diff]) {
      break;
    }
  }
  if (std::any_of(scale_shape_bak.begin() + position_of_diff, scale_shape_bak.end(),
                  [](const int val) { return val != 1; })) {
    return false;
  }
  if (scale_shape_bak == update_offset_shape_) {
    return true;
  }
  if (std::any_of(update_offset_shape_.begin(), update_offset_shape_.begin() + position_of_diff,
                  [](const int val) { return val != 1; })) {
    return false;
  }
  for (; position_of_diff < static_cast<int>(update_offset_shape_.size()); ++position_of_diff) {
    MS_CHECK_TRUE_RET(src_shape_bak[position_of_diff + axis_] == update_offset_shape_[position_of_diff], false);
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
