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

#include "tools/optimizer/graph/batchnorm_convert_scale_pass.h"
#include <vector>
#include <memory>
#include "ops/fusion/scale_fusion.h"
#include "ops/fused_batch_norm.h"
#include "src/common/log_adapter.h"
#include "ops/batch_norm.h"

namespace mindspore::opt {
using PrimFusedBatchNormPtr = std::shared_ptr<ops::FusedBatchNorm>;
namespace {
constexpr size_t kCaffeBNMeanIndex = 2;
constexpr size_t kCaffeBNVarIndex = 3;
constexpr size_t kCaffeBNScaleFactorIndex = 4;
constexpr size_t kTFBNScaleIndex = 2;
constexpr size_t kTFBNBiasIndex = 3;
constexpr size_t kTFBNMeanIndex = 4;
constexpr size_t kTFBNVarIndex = 5;
constexpr const float EPS = 1e-8;
constexpr const float POW_NUM = 0.5;
constexpr const float DEFAULT_EPS = 1e-5;
constexpr const float EPS_DEFAULT_FLOAT = 1e-8;
}  // namespace
void BatchNormConvertScalePass::CalTransBias(const AnfNodePtr &bn_mean_node, const AnfNodePtr &bn_bias_node,
                                             const float *trans_scale, float *trans_bias, int kernel_num) {
  auto bn_mean_param = bn_mean_node->cast<ParameterPtr>()->default_param();
  auto bn_mean_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_mean_param);
  auto bn_mean_data = reinterpret_cast<float *>(bn_mean_tensor->data_c());
  // cal transBias, tf : -scale*mean/sqrt(variance + eps) + bias; caffe : -mean/sqrt(variance + eps)
  // -mean/sqrt(variance + eps)
  for (int32_t i = 0; i < kernel_num; i++) {
    trans_bias[i] = -bn_mean_data[i] * trans_scale[i];
  }

  if (bn_bias_node != nullptr) {
    auto bn_bias_param = bn_bias_node->cast<ParameterPtr>()->default_param();
    auto bn_bias_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_bias_param);
    auto bn_bias_data = reinterpret_cast<float *>(bn_bias_tensor->data_c());
    // -scale*mean/sqrt(variance + eps) + bias
    for (int32_t i = 0; i < kernel_num; i++) {
      trans_bias[i] += bn_bias_data[i];
    }
  }
}

void BatchNormConvertScalePass::CalTransale(const AnfNodePtr &bn_scale_node, const AnfNodePtr &bn_var_node,
                                            float *trans_scale, float eps, int kernel_num) {
  auto bn_var_param = bn_var_node->cast<ParameterPtr>()->default_param();
  auto bn_var_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_var_param);
  auto bn_var_data = reinterpret_cast<float *>(bn_var_tensor->data_c());
  // cal transScale, tf : scale/sqrt(variance + eps); caffe : 1/sqrt(variance + eps)
  if (memcpy_s(trans_scale, kernel_num * sizeof(float), bn_var_data, kernel_num * sizeof(float)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s transScale error";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return;
  }
  // 1/sqrt(variance + eps)
  for (int32_t i = 0; i < kernel_num; i++) {
    float tmp = trans_scale[i] + eps;
    tmp = pow(tmp, POW_NUM);
    if (tmp <= 0.0f) {
      MS_LOG(ERROR) << "divisor cannot be 0";
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_ERROR);
      return;
    }
    trans_scale[i] = 1.0 / tmp;
  }
  if (bn_scale_node != nullptr) {
    auto bn_scale_param = bn_scale_node->cast<ParameterPtr>()->default_param();
    auto bn_scale_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_scale_param);
    auto bn_scale_data = reinterpret_cast<float *>(bn_scale_tensor->data_c());
    // scale/sqrt(variance + eps)
    for (int32_t i = 0; i < kernel_num; i++) {
      trans_scale[i] *= bn_scale_data[i];
    }
  }
}

int BatchNormConvertScalePass::GetChannel(const CNodePtr &cnode) {
  auto mean_node = cnode->input(kCaffeBNMeanIndex);
  auto mean_tensor = GetTensorInfo(mean_node);
  if (mean_tensor == nullptr) {
    MS_LOG(ERROR) << "weight node must be param value.";
    return lite::RET_ERROR;
  }
  auto shape = mean_tensor->shape();
  return shape[0];
}

STATUS BatchNormConvertScalePass::CalEstimatedData(const AnfNodePtr &origin_node, const AnfNodePtr &scale_factor_node) {
  if (origin_node == nullptr) {
    MS_LOG(ERROR) << "origin node is null";
    return RET_ERROR;
  }

  if (scale_factor_node == nullptr) {
    MS_LOG(ERROR) << "scale factor node is null";
    return RET_ERROR;
  }
  auto origin_param = origin_node->cast<ParameterPtr>()->default_param();
  auto origin_tensor = std::dynamic_pointer_cast<tensor::Tensor>(origin_param);
  auto origin_data = reinterpret_cast<float *>(origin_tensor->data_c());

  auto scale_factor_param = scale_factor_node->cast<ParameterPtr>()->default_param();
  auto scale_factor_tensor = std::dynamic_pointer_cast<tensor::Tensor>(scale_factor_param);
  if (scale_factor_tensor->DataSize() < 1) {
    MS_LOG(ERROR) << "scale factor data size is not equal to 1";
    return RET_ERROR;
  }
  auto scale_factor_data = (reinterpret_cast<float *>(scale_factor_tensor->data_c()))[0];
  float scale_factor = scale_factor_data == 0 ? 0 : 1.0 / scale_factor_data;
  for (int i = 0; i < origin_tensor->DataSize(); i++) {
    origin_data[i] = origin_data[i] * scale_factor;
  }
  return RET_OK;
}

int BatchNormConvertScalePass::InitFusedBatchNormNode(const CNodePtr &cnode) {
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_LOG(ERROR) << prim->name();
  auto bn_c = GetValueNode<PrimFusedBatchNormPtr>(cnode->input(0));
  MS_ASSERT(bn_c != nullptr);
  if (bn_c->GetAttr("epsilon") != nullptr) {
    epsi_ = bn_c->get_epsilon();
  } else {
    epsi_ = DEFAULT_EPS;
  }
  if (epsi_ < EPS) {
    epsi_ = EPS_DEFAULT_FLOAT;
  }
  bn_scale_node_ = cnode->input(kTFBNScaleIndex);
  bn_bias_node_ = cnode->input(kTFBNBiasIndex);
  bn_mean_node_ = cnode->input(kTFBNMeanIndex);
  bn_variance_node_ = cnode->input(kTFBNVarIndex);
  return RET_OK;
}

int BatchNormConvertScalePass::InItBatchNormNode(const CNodePtr &cnode) {
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_LOG(ERROR) << "caffe bn";
  bn_mean_node_ = cnode->input(kCaffeBNMeanIndex);
  bn_variance_node_ = cnode->input(kCaffeBNVarIndex);
  AnfNodePtr bn_scale_factor_node = cnode->input(kCaffeBNScaleFactorIndex);
  if (CheckIfNodeIsParam(bn_mean_node_) != lite::RET_OK || CheckIfNodeIsParam(bn_variance_node_) != lite::RET_OK ||
      CheckIfNodeIsParam(bn_scale_factor_node) != lite::RET_OK) {
    return false;
  }
  MS_ASSERT(utils::isa<std::shared_ptr<mindspore::ops::BatchNorm>>(prim));
  auto primc = utils::cast<std::shared_ptr<mindspore::ops::BatchNorm>>(prim);
  MS_ASSERT(primc != nullptr);
  if (primc->GetAttr("epsilon") != nullptr) {
    epsi_ = primc->get_epsilon();
  } else {
    epsi_ = DEFAULT_EPS;
  }
  if (epsi_ < EPS) {
    epsi_ = EPS_DEFAULT_FLOAT;
  }
  CalEstimatedData(bn_mean_node_, bn_scale_factor_node);
  CalEstimatedData(bn_variance_node_, bn_scale_factor_node);
  return RET_OK;
}

bool BatchNormConvertScalePass::InitAxis(const CNodePtr &cnode) {
  auto input = cnode->input(1);
  auto pre_cnode = input->cast<CNodePtr>();
  if (utils::isa<abstract::AbstractTensorPtr>(pre_cnode->abstract())) {
    auto abstract_tensor = utils::cast<abstract::AbstractTensorPtr>(pre_cnode->abstract());
    auto shape = abstract_tensor->shape()->shape();
    if (abstract_tensor->shape()->shape().empty()) {
      return false;
    }
    if (abstract_tensor->shape()->shape().size() == 4) {
      axis_ = -1;
    } else {
      axis_ = 1;
    }
  }
  return true;
}

int BatchNormConvertScalePass::InitTransBias(const FuncGraphPtr &func_graph, float *trans_bias) {
  bias_parameter_ = func_graph->add_parameter();
  MS_ASSERT(bias_parameter_ != nullptr);
  std::vector<int64_t> shape_vector = {kernel_nums_};
  auto tensor_info = lite::CreateTensorInfo(trans_bias, kernel_nums_ * sizeof(float) / sizeof(uint8_t), shape_vector,
                                            kNumberTypeFloat32);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "create tensor info failed.";
    return RET_ERROR;
  }
  auto status = lite::InitParameterFromTensorInfo(bias_parameter_, tensor_info);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "init parameter from tensor info failed";
    return RET_ERROR;
  }
  return RET_OK;
}

int BatchNormConvertScalePass::InitTransWeight(const FuncGraphPtr &func_graph, float *trans_scale) {
  weight_parameter_ = func_graph->add_parameter();
  MS_ASSERT(weight_parameter_ != nullptr);
  std::vector<int64_t> shape_vector = {kernel_nums_};
  auto weight_info = lite::CreateTensorInfo(trans_scale, kernel_nums_ * sizeof(float) / sizeof(uint8_t), shape_vector,
                                            kNumberTypeFloat32);
  if (weight_info == nullptr) {
    MS_LOG(ERROR) << "create tensor info failed.";
    return false;
  }
  auto status = lite::InitParameterFromTensorInfo(weight_parameter_, weight_info);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "init parameter from tensor info failed";
    return RET_ERROR;
  }
  return RET_OK;
}

bool BatchNormConvertScalePass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(graph != nullptr);
  auto node_list = TopoSort(func_graph->get_return());
  for (auto &node : node_list) {
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    if (!CheckPrimitiveType(node, prim::kPrimFusedBatchNorm) && !CheckPrimitiveType(node, prim::kPrimBatchNorm)) {
      continue;
    }
    auto bn_cnode = node->cast<CNodePtr>();
    auto prim = GetValueNode<PrimitivePtr>(bn_cnode->input(0));
    kernel_nums_ = GetChannel(bn_cnode);
    if (!InitAxis(bn_cnode)) {
      MS_LOG(WARNING) << "The shape of input tensor is uncertain.";
      return true;
    }
    if (CheckPrimitiveType(node, prim::kPrimFusedBatchNorm)) {
      auto status = InitFusedBatchNormNode(bn_cnode);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "InitFusedBatchNormNode failed.";
        return false;
      }
    } else if (CheckPrimitiveType(bn_cnode, prim::kPrimBatchNorm)) {
      auto status = InItBatchNormNode(bn_cnode);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "InItBatchNormNode failed.";
        return false;
      }
    } else {
      MS_LOG(ERROR) << "not caffe or tf batchnorm op.";
      return false;
    }
    auto trans_scale = new (std::nothrow) float[kernel_nums_];
    if (trans_scale == nullptr) {
      MS_LOG(ERROR) << "tensor_data is nullptr";
      return false;
    }
    auto trans_bias = new (std::nothrow) float[kernel_nums_];
    if (trans_bias == nullptr) {
      MS_LOG(ERROR) << "tensor_data is nullptr";
      delete[] trans_scale;
      return false;
    }
    CalTransale(bn_scale_node_, bn_variance_node_, trans_scale, epsi_, kernel_nums_);
    CalTransBias(bn_mean_node_, bn_bias_node_, trans_scale, trans_bias, kernel_nums_);

    // init bias
    if (InitTransBias(func_graph, trans_bias) != RET_OK) {
      MS_LOG(ERROR) << "InitTransBias failed.";
      return false;
    }

    // init weight
    if (InitTransWeight(func_graph, trans_scale) != RET_OK) {
      MS_LOG(ERROR) << "InitTransWeight failed.";
      return false;
    }

    auto scale = NewScaleNode(func_graph, bn_cnode->input(1), weight_parameter_, bias_parameter_, axis_);
    scale->set_fullname_with_scope(bn_cnode->fullname_with_scope() + "_scale");
    auto manager = func_graph->manager();
    MS_ASSERT(manager != nullptr);
    manager->Replace(bn_cnode, scale);
    delete[] trans_bias;
    delete[] trans_scale;
  }
  return true;
}

CNodePtr BatchNormConvertScalePass::NewScaleNode(const FuncGraphPtr &func_graph, const AnfNodePtr input_node,
                                                 const AnfNodePtr scale_node, const AnfNodePtr bias_node, int axis) {
  auto scale_prim = std::make_shared<ops::ScaleFusion>();
  if (scale_prim == nullptr) {
    MS_LOG(ERROR) << "create scale failed.";
    return nullptr;
  }
  scale_prim->Init(axis);
  ValueNodePtr value_node = NewValueNode(scale_prim);
  std::vector<AnfNodePtr> op_inputs = {value_node, input_node, scale_node, bias_node};
  auto scale = func_graph->NewCNode(op_inputs);
  return scale;
}
}  // namespace mindspore::opt
