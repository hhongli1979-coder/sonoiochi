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
#include <vector>
#include "tools/common/tensor_util.h"
#include "ops/fusion/full_connection.h"
#include "ops/fusion/scale_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quant_param_holder.h"
#include "nnacl/op_base.h"

namespace mindspore::opt {
namespace {
constexpr size_t kFcOutputShapeSize = 2;

int CalFcCnodeNewParameters(const CNodePtr &scale_node, const CNodePtr &fc_node) { return RET_OK; }

bool IsPrimitiveProper(const CNodePtr &scale_cnode, const CNodePtr &fc_cnode) {
  auto scale_prim = GetValueNode<std::shared_ptr<ops::ScaleFusion>>(scale_cnode->input(0));
  MS_ASSERT(scale_prim != nullptr);
  int64_t axis = scale_prim->get_axis() < 0 ? scale_prim->get_axis() + kFcOutputShapeSize : scale_prim->get_axis();
  if (axis != 1) {
    MS_LOG(INFO) << "scale axis must be 1";
    return false;
  }
  if (CheckPrimitiveType(fc_cnode, prim::kPrimFullConnection)) {
    auto pre_fc_weight_node = fc_cnode->input(kInputSizeTwo);
    if (!IsParamNode(pre_fc_weight_node)) {
      MS_LOG(INFO) << pre_fc_weight_node->fullname_with_scope() << "'s weight is not parameter";
      return false;
    }
    auto fc_primc = GetValueNode<PrimitiveCPtr>(fc_cnode->input(0));  // previous fc primitive
    MS_CHECK_TRUE_RET(fc_primc != nullptr, false);
    if (IsQuantParameterNode(fc_primc)) {
      MS_LOG(INFO) << fc_cnode->fullname_with_scope() << "is quant node";
      return false;
    }
    auto primc = utils::cast<std::shared_ptr<ops::FullConnection>>(fc_primc);
    MS_ASSERT(primc != nullptr);
    if (primc->GetAttr(ops::kActivationType) != nullptr) {
      auto activate_type = primc->get_activation_type();
      if (activate_type != NO_ACTIVATION) {
        MS_LOG(INFO) << pre_fc_weight_node->fullname_with_scope() << " has activation operator";
        return false;
      }
    }
  }

  auto curr_primc = GetValueNode<PrimitiveCPtr>(scale_cnode->input(0));  // previous fc primitive
  MS_CHECK_TRUE_RET(curr_primc != nullptr, false);
  if (IsQuantParameterNode(curr_primc)) {
    MS_LOG(INFO) << scale_cnode->fullname_with_scope() << "is quant node";
    return false;
  }
  if (CheckPrimitiveType(scale_cnode, prim::kPrimScaleFusion)) {
    auto scale_weight_node = scale_cnode->input(kInputSizeTwo);
    if (!IsParamNode(scale_weight_node)) {
      MS_LOG(INFO) << scale_weight_node->fullname_with_scope() << "'s weight is not parameter";
      return false;
    }
  }

  return true;
}
}  // namespace

int CalNewCnodeBias(const FuncGraphPtr &func_graph, const CNodePtr &curr_cnode, const CNodePtr &prev_cnode) {
  if (curr_cnode->size() <= kInputIndexThree && prev_cnode->size() <= kInputIndexThree) {
    return RET_OK;
  }

  auto scale_weight_node = curr_cnode->input(kInputSizeTwo);
  std::shared_ptr<tensor::Tensor> scale_weight_tensor = GetTensorInfo(scale_weight_node);
  MS_CHECK_TRUE_RET(scale_weight_tensor != nullptr, RET_ERROR);
  if (scale_weight_tensor->data_type() != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "only support float32 data type";
    return RET_ERROR;
  }
  std::vector<int64_t> scale_weight_shape = scale_weight_tensor->shape();
  MS_CHECK_TRUE_RET(scale_weight_shape.size() > 1, RET_ERROR);
  auto scale_weight_data = reinterpret_cast<float *>(scale_weight_tensor->data_c());
  MS_CHECK_TRUE_RET(scale_weight_data != nullptr, RET_ERROR);

  std::shared_ptr<tensor::Tensor> scale_bias_tensor = nullptr;
  float *scale_bias_data = nullptr;
  if (curr_cnode->size() >= kInputIndexThree) {
    auto scale_bias_node = curr_cnode->input(kInputSizeThree);
    scale_bias_tensor = GetTensorInfo(scale_bias_node);
    if (scale_bias_tensor->data_type() != kNumberTypeFloat32) {
      MS_LOG(ERROR) << "only support float32 data type";
      return RET_ERROR;
    }
    std::vector<int64_t> scale_bias_shape = scale_bias_tensor->shape();
    MS_CHECK_TRUE_RET(scale_bias_shape.size() == 1, RET_ERROR);
    scale_bias_data = reinterpret_cast<float *>(scale_bias_tensor->data_c());
    MS_CHECK_TRUE_RET(scale_bias_data != nullptr, RET_ERROR);
  }

  std::shared_ptr<tensor::Tensor> fc_bias_tensor = nullptr;
  float *fc_bias_data = nullptr;
  if (prev_cnode->size() <= kInputIndexThree) {
    auto new_bias_node = func_graph->add_parameter();
    std::vector<int64_t> shape_vector(scale_weight_shape[0]);
    auto tensor_info = lite::CreateTensorInfo(nullptr, 0, shape_vector, scale_weight_tensor->data_type());
    MS_CHECK_TRUE_RET(tensor_info != nullptr, RET_ERROR);
    fc_bias_data = reinterpret_cast<float *>(tensor_info->data_c());
    MS_CHECK_TRUE_RET(fc_bias_data != nullptr, RET_ERROR);
    if (EOK != memcpy_s(fc_bias_data, scale_weight_shape[0] * sizeof(float), scale_bias_data,
                        scale_weight_shape[0] * sizeof(float))) {
      MS_LOG(ERROR) << "memcpy_s data failed";
      return RET_ERROR;
    }
    auto status = lite::InitParameterFromTensorInfo(new_bias_node, tensor_info);
    MS_CHECK_TRUE_RET(status != RET_OK, RET_ERROR);
    auto bias_abstr = curr_cnode->input(kInputIndexThree)->abstract();
    MS_CHECK_TRUE_RET(bias_abstr != nullptr, RET_ERROR);
    new_bias_node->set_abstract(bias_abstr->Clone());
    prev_cnode->set_input(kInputIndexThree, new_bias_node);
    return RET_OK;
  } else {
    auto fc_bias_node = prev_cnode->input(kInputSizeThree);
    fc_bias_tensor = GetTensorInfo(fc_bias_node);
    if (fc_bias_tensor->data_type() != kNumberTypeFloat32) {
      MS_LOG(ERROR) << "only support float32 data type";
      return RET_ERROR;
    }
    std::vector<int64_t> fc_bias_shape = fc_bias_tensor->shape();
    MS_CHECK_TRUE_RET(fc_bias_shape.size() == 1, RET_ERROR);
    fc_bias_data = reinterpret_cast<float *>(fc_bias_tensor->data_c());
    MS_CHECK_TRUE_RET(fc_bias_data != nullptr, RET_ERROR);
  }

  size_t elem_size = scale_weight_shape[0];
  for (size_t i = 0; i < elem_size; ++i) {
    fc_bias_data[i] = fc_bias_data[i] * scale_weight_data[i];
    if (scale_bias_data != nullptr) {
      fc_bias_data[i] += scale_bias_data[i];
    }
  }
  return RET_OK;
}

int CalNewCnodeScale(const CNodePtr &curr_cnode, const CNodePtr &prev_cnode) {
  auto scale_weight_node = curr_cnode->input(kInputSizeTwo);
  std::shared_ptr<tensor::Tensor> scale_weight_tensor = GetTensorInfo(scale_weight_node);
  MS_CHECK_TRUE_RET(scale_weight_tensor != nullptr, RET_ERROR);
  if (scale_weight_tensor->data_type() != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "only support float32 data type";
    return RET_ERROR;
  }
  std::vector<int64_t> scale_weight_shape = scale_weight_tensor->shape();
  MS_CHECK_TRUE_RET(scale_weight_shape.size() > 1, RET_ERROR);
  auto scale_weight_data = reinterpret_cast<float *>(scale_weight_tensor->data_c());
  MS_CHECK_TRUE_RET(scale_weight_data != nullptr, RET_ERROR);

  auto fc_weight_node = prev_cnode->input(kInputSizeTwo);
  std::shared_ptr<tensor::Tensor> fc_weight_tensor = GetTensorInfo(fc_weight_node);
  if (fc_weight_tensor->data_type() != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "only support float32 data type";
    return RET_ERROR;
  }
  std::vector<int64_t> fc_weight_shape = fc_weight_tensor->shape();
  MS_CHECK_TRUE_RET(fc_weight_shape.size() > 1, RET_ERROR);
  auto fc_weight_data = reinterpret_cast<float *>(fc_weight_tensor->data_c());
  MS_CHECK_TRUE_RET(fc_weight_data != nullptr, RET_ERROR);

  size_t row = fc_weight_shape[0];
  size_t col = fc_weight_shape[1];
  for (size_t i = 0; i < row; ++i) {
    for (size_t j = 0; j < col; ++j) {
      fc_weight_data[i * col + j] = fc_weight_data[i * col + j] * scale_weight_data[i];
    }
  }

  auto scale_prim = GetValueNode<std::shared_ptr<ops::ScaleFusion>>(curr_cnode->input(0));
  if (scale_prim->GetAttr(ops::kActivationType) != nullptr) {
    auto fc_prim = GetValueNode<std::shared_ptr<ops::FullConnection>>(prev_cnode->input(0));
    fc_prim->set_activation_type(scale_prim->get_activation_type());
  }
  return RET_OK;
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

const AnfNodePtr FullConnectedScaleFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                                   const EquivPtr &equiv) const {
  if (func_graph == nullptr || node == nullptr) {
    return nullptr;
  }

  auto curr_cnode = node->cast<CNodePtr>();
  if (curr_cnode == nullptr || curr_cnode->size() < kInputSizeThree) {
    return nullptr;
  }
  if (IsMarkedTrainOp(curr_cnode)) {
    return nullptr;
  }

  auto prev_node = curr_cnode->input(1);
  auto prev_cnode = prev_node->cast<CNodePtr>();
  MS_CHECK_TRUE_RET(prev_cnode != nullptr, nullptr);
  if (IsMultiOutputTensors(func_graph, prev_cnode) || !IsPrimitiveProper(curr_cnode, prev_cnode)) {
    return nullptr;
  }
  if (IsMarkedTrainOp(curr_cnode)) {
    return nullptr;
  }

  if (CalNewCnodeBias(func_graph, curr_cnode, prev_cnode) != RET_OK ||
      CalNewCnodeScale(curr_cnode, prev_cnode) != RET_OK) {
    MS_LOG(ERROR) << curr_cnode->fullname_with_scope() << " failed to fusion with "
                  << prev_cnode->fullname_with_scope();
    return nullptr;
  }

  // delete prev_fc_cnode
  auto manager = func_graph->manager();
  (void)manager->Replace(curr_cnode, prev_cnode);
  MS_LOG(INFO) << curr_cnode->fullname_with_scope() << " fusion success";

  return nullptr;
}
}  // namespace mindspore::opt
