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

#include "tools/optimizer/fusion/power_eltwise_fusion.h"
#include <memory>
#include <vector>
#include "tools/common/tensor_util.h"
#include "ops/fusion/pow_fusion.h"
#include "ops/eltwise.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quant_param_holder.h"
#include "nnacl/op_base.h"

namespace mindspore::opt {
namespace {
constexpr float kEpsilon = 0.0001;

bool CheckPowerNode(const std::shared_ptr<mindspore::ops::PowFusion> &power_prim, const CNodePtr &power_cnode) {
  if (!CheckPrimitiveType(power_cnode, prim::kPrimPower)) {
    MS_LOG(INFO) << power_cnode->fullname_with_scope() << " is not power node";
    return false;
  }
  if (IsMarkedTrainOp(power_cnode)) {
    return false;
  }
  if (IsQuantParameterNode(power_prim)) {
    MS_LOG(INFO) << power_cnode->fullname_with_scope() << "is quant node";
    return false;
  }
  MS_CHECK_TRUE_RET(power_prim->GetAttr(ops::kShift) != nullptr, false);
  float shift = power_prim->get_shift();
  if (shift >= kEpsilon) {
    return false;
  }
  auto power_param = power_cnode->input(kInputIndexTwo);
  MS_CHECK_TRUE_RET(power_param != nullptr, false);
  if (!utils::isa<Parameter>(power_param)) {
    return false;
  }
  std::shared_ptr<tensor::Tensor> power_tensor = GetTensorInfo(power_param);
  MS_CHECK_TRUE_RET(power_tensor != nullptr, RET_ERROR);
  if (power_tensor->data_type() != kNumberTypeFloat32) {
    MS_LOG(INFO) << "only support float32 data type";
    return false;
  }
  MS_CHECK_TRUE_RET(power_tensor->ElementsNum() > 0, false);
  auto curr_weight_data = reinterpret_cast<float *>(power_tensor->data_c());
  if (std::abs(curr_weight_data[0] - 1) >= kEpsilon) {
    return false;
  }
  return true;
}

bool IsPrimitiveProper(const FuncGraphPtr &func_graph, const CNodePtr &eltwise_cnode) {
  MS_CHECK_TRUE_RET(eltwise_cnode != nullptr, false);
  auto eltwise_prim = utils::cast<std::shared_ptr<mindspore::ops::Eltwise>>(eltwise_cnode->input(0));
  MS_CHECK_TRUE_RET(eltwise_prim == nullptr, false);
  if (eltwise_prim->GetAttr(ops::kMode) != nullptr && eltwise_prim->get_mode() != EltwiseMode::SUM) {
    return false;
  }

  if (!utils::isa<CNode>(eltwise_cnode->input(1)) || !utils::isa<CNode>(eltwise_cnode->input(kInputIndexTwo))) {
    return false;
  }
  auto left_power_node = eltwise_cnode->input(1);
  MS_CHECK_TRUE_RET(left_power_node == nullptr, false);
  auto left_power_cnode = left_power_node->cast<CNodePtr>();
  auto right_power_node = eltwise_cnode->input(kInputIndexTwo);
  MS_CHECK_TRUE_RET(right_power_node == nullptr, false);
  auto right_power_cnode = right_power_node->cast<CNodePtr>();
  if (left_power_cnode->input(1) != right_power_cnode->input(1)) {
    return false;
  }

  if (left_power_cnode == nullptr || IsMultiOutputTensors(func_graph, left_power_cnode)) {
    return false;
  }
  auto left_power_primc = GetValueNode<PrimitiveCPtr>(left_power_cnode->input(0));
  MS_CHECK_TRUE_RET(left_power_primc != nullptr, false);
  auto left_power_prim = utils::cast<std::shared_ptr<mindspore::ops::PowFusion>>(left_power_primc);
  if (!CheckPowerNode(left_power_prim, left_power_cnode)) {
    return false;
  }

  if (right_power_cnode == nullptr || IsMultiOutputTensors(func_graph, right_power_cnode)) {
    return false;
  }
  auto right_power_primc = GetValueNode<PrimitiveCPtr>(right_power_cnode->input(0));
  MS_CHECK_TRUE_RET(right_power_primc != nullptr, false);
  auto right_power_prim = utils::cast<std::shared_ptr<mindspore::ops::PowFusion>>(right_power_primc);
  if (!CheckPowerNode(right_power_prim, right_power_cnode)) {
    return false;
  }
  MS_CHECK_TRUE_RET(left_power_prim->GetAttr(ops::kScale) != nullptr, false);
  MS_CHECK_TRUE_RET(right_power_prim->GetAttr(ops::kScale) != nullptr, false);
  float left_scale = left_power_prim->get_scale();
  float right_scale = right_power_prim->get_scale();
  if (std::abs(left_scale + right_scale - 1) >= kEpsilon) {
    return false;
  }

  return true;
}
}  // namespace

const BaseRef PowerEltwisedFusion::DefinePattern() const {
  auto is_power1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimPowFusion>);
  MS_CHECK_TRUE_RET(is_power1 != nullptr, {});
  auto is_power2 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimPowFusion>);
  MS_CHECK_TRUE_RET(is_power2 != nullptr, {});
  auto is_eltwise = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimEltwise>);
  MS_CHECK_TRUE_RET(is_eltwise != nullptr, {});
  auto is_seq_var = std::make_shared<SeqVar>();
  MS_CHECK_TRUE_RET(is_seq_var != nullptr, {});
  return VectorRef({is_eltwise, is_power1, is_power2, is_seq_var});
}

const AnfNodePtr PowerEltwisedFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                              const EquivPtr &) const {
  if (func_graph == nullptr || node == nullptr) {
    return nullptr;
  }

  auto eltwise_cnode = node->cast<CNodePtr>();
  if (eltwise_cnode == nullptr || eltwise_cnode->size() != kInputIndexThree) {
    return nullptr;
  }

  if (!IsPrimitiveProper(func_graph, eltwise_cnode)) {
    return nullptr;
  }

  auto power_node = eltwise_cnode->input(1);
  MS_CHECK_TRUE_RET(power_node != nullptr, nullptr);
  auto power_cnode = power_node->cast<CNodePtr>();
  // delete Cnode
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, nullptr);
  (void)manager->Replace(eltwise_cnode, power_cnode->input(1));
  MS_LOG(INFO) << eltwise_cnode->fullname_with_scope() << " fusion success";
  return nullptr;
}
}  // namespace mindspore::opt
