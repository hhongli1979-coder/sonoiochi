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

#include "tools/optimizer/fusion/fullconnected_scale_fusion.h"
#include <memory>
#include "ops/fusion/full_connection.h"
#include "ops/fusion/scale_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quant_param_holder.h"
#include "nnacl/op_base.h"

namespace mindspore::opt {
PrimitiveCPtr FullConnectedScaleFusion::BuildNewPrimitive(const CNodePtr &curr_cnode,
                                                          const CNodePtr &prev_cnode) const {
  auto prim = prev_cnode->input(0);
  MS_CHECK_TRUE_MSG(prim != nullptr, nullptr, "failed to get fullconnected primitive");
  auto fc_primc = GetValueNode<std::shared_ptr<ops::FullConnection>>(prim);
  if (curr_cnode->size() >= kInputIndexThree || prev_cnode->size() >= kInputIndexFour) {
    fc_primc->set_has_bias(true);
  } else {
    fc_primc->set_has_bias(false);
  }

  auto scale_prim = GetValueNode<std::shared_ptr<ops::ScaleFusion>>(curr_cnode->input(0));
  if (scale_prim->GetAttr(ops::kActivationType) != nullptr) {
    fc_primc->set_activation_type(scale_prim->get_activation_type());
  }
  return fc_primc;
}

int FullConnectedScaleFusion::CalNewBiasImpl(float *curr_weight_data, float *curr_bias_data,
                                             std::vector<int64_t> prev_bias_shape, float *prev_bias_data) const {
  int64_t elem_size = prev_bias_shape[0];
  for (int64_t i = 0; i < elem_size; ++i) {
    prev_bias_data[i] = prev_bias_data[i] * curr_weight_data[i];
    if (curr_bias_data != nullptr) {
      prev_bias_data[i] += curr_bias_data[i];
    }
  }
  return RET_OK;
}

int FullConnectedScaleFusion::CalNewScaleImpl(float *curr_weight_data, std::vector<int64_t> prev_weight_shape,
                                              float *prev_weight_data, const AnfNodePtr &) const {
  int row = prev_weight_shape[0];
  int col = prev_weight_shape[1];
  for (int i = 0; i < row; ++i) {
    for (int j = 0; j < col; ++j) {
      prev_weight_data[i * col + j] = prev_weight_data[i * col + j] * curr_weight_data[i];
    }
  }
  return RET_OK;
}

bool FullConnectedScaleFusion::CheckPrevCnodeProper(const CNodePtr &prev_cnode) const {
  if (!CheckPrimitiveType(prev_cnode, prim::kPrimFullConnection)) {
    MS_LOG(INFO) << prev_cnode->fullname_with_scope() << "is not fullconnected node";
    return false;
  }

  auto fc_weight_node = prev_cnode->input(kInputSizeTwo);
  if (!IsParamNode(fc_weight_node)) {
    MS_LOG(INFO) << prev_cnode->fullname_with_scope() << "'s weight is not parameter";
    return false;
  }

  if (prev_cnode->size() > kInputSizeThree) {
    auto fc_bias_node = prev_cnode->input(kInputSizeThree);
    if (!IsParamNode(fc_bias_node)) {
      MS_LOG(INFO) << prev_cnode->fullname_with_scope() << "'s bias is not parameter";
      return false;
    }
  }

  auto fc_primc = GetValueNode<PrimitiveCPtr>(prev_cnode->input(0));  // previous fc primitive
  MS_CHECK_TRUE_RET(fc_primc != nullptr, false);
  if (IsQuantParameterNode(fc_primc)) {
    MS_LOG(INFO) << prev_cnode->fullname_with_scope() << "is quant node";
    return false;
  }
  auto primc = utils::cast<std::shared_ptr<ops::FullConnection>>(fc_primc);
  MS_CHECK_TRUE_RET(primc != nullptr, false);
  if (primc->GetAttr(ops::kActivationType) != nullptr) {
    auto activate_type = primc->get_activation_type();
    if (activate_type != NO_ACTIVATION) {
      MS_LOG(INFO) << fc_weight_node->fullname_with_scope() << " has activation operator";
      return false;
    }
  }

  return true;
}

const BaseRef FullConnectedScaleFusion::DefinePattern() const {
  auto is_fc = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimFullConnection>);
  MS_CHECK_TRUE_RET(is_fc != nullptr, {});
  auto is_scale = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimScaleFusion>);
  MS_CHECK_TRUE_RET(is_scale != nullptr, {});
  auto is_param = std::make_shared<CondVar>(IsParamNode);
  MS_CHECK_TRUE_RET(is_param != nullptr, {});
  auto is_seq_var = std::make_shared<SeqVar>();
  MS_CHECK_TRUE_RET(is_seq_var != nullptr, {});
  return VectorRef({is_scale, is_fc, is_param, is_seq_var});
}
}  // namespace mindspore::opt
