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

#include "tools/optimizer/fusion/matmul_bn_fusion.h"
#include <memory>
#include "ops/fusion/conv2d_fusion.h"
#include "tools/common/tensor_util.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "securec/include/securec.h"
#include "nnacl/op_base.h"

namespace mindspore::opt {

STATUS CalEstimatedData(const AnfNodePtr &origin_node, const AnfNodePtr &scale_factor_node) {
  if (origin_node == nullptr) {
    MS_LOG(ERROR) << "origin node is null";
    return RET_ERROR;
  }

  if (scale_factor_node == nullptr) {
    MS_LOG(ERROR) << "scale factor node is null";
    return RET_ERROR;
  }
  auto origin_param = origin_node->cast<ParameterPtr>()->default_param();
  MS_CHECK_TRUE_RET(origin_param != nullptr, RET_ERROR);
  auto origin_tensor = std::dynamic_pointer_cast<tensor::Tensor>(origin_param);
  MS_CHECK_TRUE_RET(origin_tensor != nullptr, RET_ERROR);
  auto origin_data = reinterpret_cast<float *>(origin_tensor->data_c());

  auto scale_factor_param = scale_factor_node->cast<ParameterPtr>()->default_param();
  MS_CHECK_TRUE_RET(scale_factor_param != nullptr, RET_ERROR);
  auto scale_factor_tensor = std::dynamic_pointer_cast<tensor::Tensor>(scale_factor_param);
  MS_CHECK_TRUE_RET(scale_factor_tensor != nullptr, RET_ERROR);
  if (scale_factor_tensor->DataSize() < 1) {
    MS_LOG(ERROR) << "scale factor data size is not equal to 1";
    return RET_ERROR;
  }
  auto scale_factor_data = (reinterpret_cast<float *>(scale_factor_tensor->data_c()))[0];
  float scale_factor = scale_factor_data == 0 ? 0 : 1 / scale_factor_data;
  for (int i = 0; i < origin_tensor->DataSize(); i++) {
    origin_data[i] = origin_data[i] * scale_factor;
  }
  return RET_OK;
}

void GenerateNewWeightMatmul(float *dst_weight, const float *conv_weight, const float *scale_weight,
                             int weight_shape_size, int kernel_num) {
  MS_ASSERT(dst_weight != nullptr && conv_weight != nullptr && scale_weight != nullptr);
  if (kernel_num <= 0) {
    return;
  }
    auto kernel_size = weight_shape_size / kernel_num;
    for (int i = 0; i < kernel_num; i++) {
      for (int j = 0; j < kernel_size; j++) {
        dst_weight[i+  kernel_size * j] = conv_weight[i+  kernel_size * j] * scale_weight[j];
      }
    }
 
}

void GenerateNewWeightFullConnection(float *dst_weight, const float *scale_weight,
                                      const tensor::TensorPtr &weight_tensor,int kernel_num) {
   MS_ASSERT(dst_weight != nullptr && conv_weight != nullptr && scale_weight != nullptr);
  if (kernel_num <= 0) {
    return;
  }
  auto kernel_size = weight_shape_size / kernel_num;
  for (int i = 0; i < kernel_num; i++) {
    for (int j = 0; j < kernel_size; j++) {
      dst_weight[i * kernel_size + j] = conv_weight[i * kernel_size + j] * scale_weight[i];
    }
  }
}

void CalTransScale(const AnfNodePtr &bn_scale_node, const AnfNodePtr &bn_var_node, float *trans_scale, float eps,
                 int kernel_num) {
  MS_ASSERT(bn_scale_node != nullptr && bn_var_node != nullptr && trans_scale != nullptr);
  auto bn_var_param = bn_var_node->cast<ParameterPtr>()->default_param();
  MS_ASSERT(bn_var_param != nullptr);
  auto bn_var_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_var_param);
  MS_ASSERT(bn_var_tensor != nullptr);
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
    tmp = pow(tmp, kPowNum);
    if (tmp <= 0.0f) {
      MS_LOG(ERROR) << "divisor cannot be 0";
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_ERROR);
      return;
    }
    trans_scale[i] = 1 / tmp;
  }

  if (bn_scale_node != nullptr) {
    auto bn_scale_param = bn_scale_node->cast<ParameterPtr>()->default_param();
    MS_ASSERT(bn_scale_param != nullptr);
    auto bn_scale_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_scale_param);
    MS_ASSERT(bn_scale_tensor != nullptr);
    auto bn_scale_data = reinterpret_cast<float *>(bn_scale_tensor->data_c());
    // scale/sqrt(variance + eps)
    for (int32_t i = 0; i < kernel_num; i++) {
      trans_scale[i] *= bn_scale_data[i];
    }
  }
}

void CalTransBias(const AnfNodePtr &bn_mean_node, const AnfNodePtr &bn_bias_node, const float *trans_scale,
                  float *trans_bias, int kernel_num) {
  MS_ASSERT(bn_mean_node != nullptr && bn_bias_node != nullptr && trans_scale != nullptr && trans_bias != nullptr);
  auto bn_mean_param = bn_mean_node->cast<ParameterPtr>()->default_param();
  MS_ASSERT(bn_mean_param != nullptr);
  auto bn_mean_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_mean_param);
  MS_ASSERT(bn_mean_tensor != nullptr);
  auto bn_mean_data = reinterpret_cast<float *>(bn_mean_tensor->data_c());
  // cal transBias, tf : -scale*mean/sqrt(variance + eps) + bias; caffe : -mean/sqrt(variance + eps)
  // -mean/sqrt(variance + eps)
  for (int32_t i = 0; i < kernel_num; i++) {
    trans_bias[i] = -bn_mean_data[i] * trans_scale[i];
  }

  if (bn_bias_node != nullptr) {
    auto bn_bias_param = bn_bias_node->cast<ParameterPtr>()->default_param();
    MS_ASSERT(bn_bias_param != nullptr);
    auto bn_bias_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_bias_param);
    MS_ASSERT(bn_bias_tensor != nullptr);
    auto bn_bias_data = reinterpret_cast<float *>(bn_bias_tensor->data_c());
    // -scale*mean/sqrt(variance + eps) + bias
    for (int32_t i = 0; i < kernel_num; i++) {
      trans_bias[i] += bn_bias_data[i];
    }
  }
}

int MatmulBatchNormFusion::GetOutChannels(const CNodePtr &bn_cnode) {
  MS_ASSERT(bn_cnode != nullptr);
  auto pre_node = bn_node->input(1);
  auto pre_cnode = pre_node->cast<CNodePtr>();
  
  auto pre_abstr = pre_cnode->abstract();
  abstract::BaseShapePtr base_shape_ptr = pre_abstr->GetShapeTrack();
  abstract::Shape shape_ptr = std::dynamic_pointer_cast<abstract::Shape>(base_shape_ptr);
  bn_in_shape_ = shape_ptr->shape();
  if (bn_in_shape_.size()<2) {
    MS_LOG(ERROR) <pre_cnode->fullname_with_scope()<<"'s shape dims is less 2";
    return 0;
  }

  auto bn_scale_node = bn_cnode->input(1);
  auto bn_scale_param = bn_scale_node->cast<ParameterPtr>()->default_param();
  auto bn_scale_tensor = std::dynamic_pointer_cast<tensor::Tensor>(bn_scale_param);
  auto bn_scale_shape_ = bn_scale_tensor->shape();
  if (scale_shape_.size() == 0 || scale_shape_[0] != in_shape[1]) {
    MS_LOG(ERROR) << pre_cnode->fullname_with_scope()<<"'s dims is mismatching with "
                  << bn_cnode->fullname_with_scope();
    return 0;
  }
  
  // int in_features = 0;
  auto pre_weight_node = pre_cnode->input(kConvWeightIndex);
  auto pre_weight_param = pre_weight_node->cast<ParameterPtr>()->default_param();
  auto pre_weight_tensor = std::dynamic_pointer_cast<tensor::Tensor>(pre_weight_param);
  MS_CHECK_TRUE_RET(pre_weight_tensor != nullptr, RET_ERROR);
  pre_weight_shape_ = pre_weight_tensor->shape();
  if (pre_weight_shape.size() < 2) {
    MS_LOG(ERORR) << "";
    return 0;
  }

  return bn_in_shape_[1];
}

void MatmulBatchNormFusion::GenTransParam(const CNodePtr &transform_node, int kernel_nums, float *trans_scale,
                                        float *trans_bias) const {
  MS_ASSERT(transform_node != nullptr);
  if (trans_scale == nullptr) {
    MS_LOG(ERROR) << "new transScale failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
    return;
  }
  if (trans_bias == nullptr) {
    MS_LOG(ERROR) << "new transBias failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
    return;
  }
  if (memset_s(trans_scale, kernel_nums * sizeof(float), 0, kernel_nums * sizeof(float)) != EOK) {
    MS_LOG(ERROR) << "memset transScale failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return;
  }
  if (memset_s(trans_bias, kernel_nums * sizeof(float), 0, kernel_nums * sizeof(float)) != EOK) {
    MS_LOG(ERROR) << "memset transBias failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return;
  }

  InitTransParam(transform_node, kernel_nums, trans_scale, trans_bias);
}

void MatmulBatchNormFusion::InitTransParam(const CNodePtr &bn_node, int kernel_num, float *trans_scale,
                                         float *trans_bias) const {
  /*
  BatchNorm weight Tensor definition:
   caffe
     mean  --0
     variance  --1
     scale_factor  --2
   tensorflow
     scale    -- 0
     bias        --1
     estimated_mean  --2
     estimated_variance  --3
  */
  MS_ASSERT(bn_node != nullptr);
  MS_ASSERT(trans_bias != nullptr);
  MS_ASSERT(trans_scale != nullptr);
  AnfNodePtr bn_mean_node = nullptr;
  AnfNodePtr bn_variance_node = nullptr;
  AnfNodePtr bn_scale_node = nullptr;
  AnfNodePtr bn_bias_node = nullptr;
  float eps = 0;
  auto primitive_c = GetValueNode<PrimitiveCPtr>(bn_node->input(0));
  MS_ASSERT(primitive_c != nullptr);
  if (CheckPrimitiveType(bn_node, prim::kPrimBatchNorm)) {
    bn_mean_node = bn_node->input(kCaffeBNMeanIndex);
    bn_variance_node = bn_node->input(kCaffeBNVarIndex);
    AnfNodePtr bn_scale_factor_node = bn_node->input(kCaffeBNScaleFactorIndex);
    if (!bn_mean_node->isa<Parameter>() || !bn_variance_node->isa<Parameter>() ||
        !bn_scale_factor_node->isa<Parameter>()) {
      return;
    }
    auto primc = utils::cast<std::shared_ptr<mindspore::ops::BatchNorm>>(primitive_c);
    MS_ASSERT(primc != nullptr);
    if (primc->GetAttr("epsilon") != nullptr) {
      eps = primc->get_epsilon();
    } else {
      eps = kDefaultEps;
    }
    CalEstimatedData(bn_mean_node, bn_scale_factor_node);
    CalEstimatedData(bn_variance_node, bn_scale_factor_node);
  } else if (CheckPrimitiveType(bn_node, prim::kPrimFusedBatchNorm)) {
    bn_scale_node = bn_node->input(kTFBNScaleIndex);
    bn_bias_node = bn_node->input(kTFBNBiasIndex);
    bn_mean_node = bn_node->input(kTFBNMeanIndex);
    bn_variance_node = bn_node->input(kTFBNVarIndex);
    auto primc = utils::cast<std::shared_ptr<mindspore::ops::FusedBatchNorm>>(primitive_c);
    MS_ASSERT(primc != nullptr);
    if (primc->GetAttr("epsilon") != nullptr) {
      eps = primc->get_epsilon();
    } else {
      eps = kDefaultEps;
    }
  } else {
    MS_LOG(ERROR) << "not caffe or tf batchnorm op.";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_INVALID_OP_ATTR);
    return;
  }
  if (!bn_mean_node->isa<Parameter>() || !bn_variance_node->isa<Parameter>()) {
    return;
  }
  if (eps < kEps) {
    eps = kEps;
  }

  CalTransScale(bn_scale_node, bn_variance_node, trans_scale, eps, kernel_num);
  CalTransBias(bn_mean_node, bn_bias_node, trans_scale, trans_bias, kernel_num);
}

void MatmulBatchNormFusion::GenTransParam(const CNodePtr &transform_node, int kernel_nums, float *trans_scale,
                                        float *trans_bias) const {
  MS_ASSERT(transform_node != nullptr);
  if (trans_scale == nullptr) {
    MS_LOG(ERROR) << "new transScale failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
    return;
  }
  if (trans_bias == nullptr) {
    MS_LOG(ERROR) << "new transBias failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_NULL_PTR);
    return;
  }
  if (memset_s(trans_scale, kernel_nums * sizeof(float), 0, kernel_nums * sizeof(float)) != EOK) {
    MS_LOG(ERROR) << "memset transScale failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return;
  }
  if (memset_s(trans_bias, kernel_nums * sizeof(float), 0, kernel_nums * sizeof(float)) != EOK) {
    MS_LOG(ERROR) << "memset transBias failed";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return;
  }

  InitTransParam(transform_node, kernel_nums, trans_scale, trans_bias);
}
constexpr size_t kMatmulWeightIndex = 2;
constexpr size_t kMatmulBiasIndex = 3;
constexpr size_t kMatmulNoBiasLen = 3;
constexpr size_t kMatmulWithBiasLen = 4;

constexpr size_t kCaffeBNMeanIndex = 2;
constexpr size_t kCaffeBNVarIndex = 3;
constexpr size_t kCaffeBNScaleFactorIndex = 4;
constexpr size_t kTFBNScaleIndex = 2;
constexpr size_t kTFBNBiasIndex = 3;
constexpr size_t kTFBNMeanIndex = 4;
constexpr size_t kTFBNVarIndex = 5;
constexpr float kEps = 1e-8;
constexpr float kPowNum = 0.5;
constexpr float kDefaultEps = 1e-5;

int MatmulBatchNormFusion::GenNewMatmulTensor(const FuncGraphPtr &func_graph, const CNodePtr &pre_node, int kernel_num,
                                          const float *trans_scale, const float *trans_bias) const {
  MS_ASSERT(func_graph != nullptr && pre_node != nullptr);
  MS_ASSERT(trans_scale != nullptr && trans_bias != nullptr);
  AnfNodePtr pre_weight_node = nullptr;
  AnfNodePtr pre_bias_node = nullptr;
  if (pre_node->inputs().size() == kMatmulNoBiasLen) {
    pre_weight_node = pre_node->input(kMatmulWeightIndex);
  } else if (pre_node->inputs().size() == kMatmulWithBiasLen) {
    pre_weight_node = pre_node->input(kMatmulWeightIndex);
    pre_bias_node = pre_node->input(kMatmulBiasIndex);
  } else {
    MS_LOG(ERROR) << "previous node of batchnormalization:" << pre_node->DebugString() << "inputs size must 3 or 4";
    return lite::RET_ERROR;
  }
  if (!pre_weight_node->isa<Parameter>()) {
    MS_LOG(ERROR) << "scale weight node not parameter node";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_INVALID_OP_ATTR);
    return lite::RET_ERROR;
  }
  if (pre_bias_node != nullptr && !pre_bias_node->isa<Parameter>()) {
    MS_LOG(ERROR) << "scale bias node not parameter node";
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_INVALID_OP_ATTR);
    return lite::RET_ERROR;
  }

  auto pre_weight_param = pre_weight_node->cast<ParameterPtr>()->default_param();
  auto weight_tensor = std::dynamic_pointer_cast<tensor::Tensor>(pre_weight_param);
  tensor::TensorPtr new_weight_tensor;
  if (bn_in_shape_.size() == pre_weight_shape_.size()) {
    new_weight_tensor = lite::CreateTensorInfo(weight_tensor->data_c(), weight_tensor->DataSize() * sizeof(float),
                                               weight_tensor->shape(), weight_tensor->data_type());
    if (new_weight_tensor == nullptr) {
      MS_LOG(ERROR) << "create tensor info failed.";
      return lite::RET_ERROR;
    }
    if (CalNewWeightTensor(prev_node, new_weight_tensor, kernel_num, trans_scale) != lite::RET_OK) {
      MS_LOG(WARNING) << "generate a new weight tensor failed.";
      return lite::RET_ERROR;
    }       
  } else if(bn_in_shape_.size() == pre_weight_shape_.size()+2) {
    new_weight_tensor = lite::CreateTensorInfo(weight_tensor->data_c(), kernel_num*weight_tensor->DataSize() * sizeof(float),
                                               weight_tensor->shape(), weight_tensor->data_type());
    if (new_weight_tensor == nullptr) {
      MS_LOG(ERROR) << "create tensor info failed.";
      return lite::RET_ERROR;
    }
    if (IncreWeightTensorDims(prev_node, new_weight_tensor, kernel_num, trans_scale) != lite::RET_OK) {
      MS_LOG(WARNING) << "generate a new weight tensor failed.";
      return lite::RET_ERROR;
    }   
  }
  
  float *bias_data = nullptr;
  bool bias_flag = false;
  if (conv_bias_node != nullptr) {
    auto conv_bias_param = conv_bias_node->cast<ParameterPtr>()->default_param();
    auto bias_tensor = std::dynamic_pointer_cast<tensor::Tensor>(conv_bias_param);
    bias_data = reinterpret_cast<float *>(bias_tensor->data_c());
    bias_flag = true;
  } else {
    bias_data = new (std::nothrow) float[kernel_num];
    if (bias_data == nullptr) {
      MS_LOG(ERROR) << "tensor_data is nullptr";
      return lite::RET_ERROR;
    }
    if (memset_s(bias_data, kernel_num * sizeof(float), 0, kernel_num * sizeof(float)) != EOK) {
      delete[] bias_data;
      return lite::RET_ERROR;
    }
  }
  CalNewBiasTensor(bias_data, kernel_num, bias_flag, trans_scale, trans_bias);
  if (!bias_flag) {
    auto bias_node = AddNewBiasNode(bias_data, func_graph, kernel_num, weight_tensor->data_type());
    if (bias_node == nullptr) {
      MS_LOG(ERROR) << "generate a new bias node failed.";
      return lite::RET_ERROR;
    }
    delete[] bias_data;
    bias_node->set_name(conv_node->fullname_with_scope() + "_bias");
    conv_node->add_input(bias_node);
  }
  auto new_weight_paramter = func_graph->add_parameter();
  if (new_weight_paramter == nullptr) {
    MS_LOG(ERROR) << "new_weight_paramter is nullptr";
    return lite::RET_ERROR;
  }
  new_weight_paramter->set_default_param(new_weight_tensor);
  new_weight_paramter->set_abstract(conv_weight_node->abstract());
  new_weight_paramter->set_name(conv_node->fullname_with_scope() + conv_weight_node->fullname_with_scope());
  conv_node->set_input(kConvWeightIndex, new_weight_paramter);
  return lite::RET_OK;
}

int MatmulBatchNormFusion::CalNewWeightTensor(const CNodePtr &prev_node, const tensor::TensorPtr &weight_tensor,
                                            int kernel_num, const float *trans_scale) const {
  MS_ASSERT(conv_node != nullptr);
  MS_ASSERT(weight_data != nullptr);
  MS_ASSERT(trans_scale != nullptr);
  if (weight_tensor->shape().size() > kInputSizeFour) {
    MS_LOG(ERROR) << "weight tensor shape error";
    return lite::RET_ERROR;
  }
  auto weight_shape_size = weight_tensor->DataSize();
  MS_CHECK_TRUE_RET(weight_shape_size > 0, lite::RET_ERROR);
  auto tmp_weight_data = new (std::nothrow) float[kernel_num * weight_shape_size];
  if (tmp_weight_data == nullptr) {
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return lite::RET_ERROR;
  }
  auto data_size = weight_shape_size * sizeof(float);
  if (memset_s(tmp_weight_data, data_size, 0, data_size) != EOK) {
    MS_LOG(ERROR) << "memset newWeightData failed";
    delete[] tmp_weight_data;
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return lite::RET_ERROR;
  }
  auto weight_data = reinterpret_cast<float *>(weight_tensor->data_c());
  GeneratePreNodeNewWeight(tmp_weight_data, weight_data, trans_scale, weight_shape_size, kernel_num);
  auto ret = memcpy_s(weight_data, data_size, tmp_weight_data, data_size);
  delete[] tmp_weight_data;
  if (ret != EOK) {
    MS_LOG(ERROR) << "memcpy error: " << ret;
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return lite::RET_ERROR;
  }

  return lite::RET_OK;
}

int MatmulBatchNormFusion::IncreWeightTensorDims(const CNodePtr &prev_node, const tensor::TensorPtr &weight_tensor,
                                            int kernel_num, const float *trans_scale) const {
  MS_ASSERT(conv_node != nullptr);
  MS_ASSERT(weight_data != nullptr);
  MS_ASSERT(trans_scale != nullptr);
  // if (weight_tensor->shape().size() > kInputSizeFour) {
  //   MS_LOG(ERROR) << "weight tensor shape error";
  //   return lite::RET_ERROR;
  // }
  auto weight_shape_size = weight_tensor->DataSize();
  MS_CHECK_TRUE_RET(weight_shape_size > 0, lite::RET_ERROR);
  
  auto tmp_weight_data = new (std::nothrow) float[weight_shape_size];
  if (tmp_weight_data == nullptr) {
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return lite::RET_ERROR;
  }
  auto data_size = weight_shape_size * sizeof(float);
  if (memset_s(tmp_weight_data, data_size, 0, data_size) != EOK) {
    MS_LOG(ERROR) << "memset newWeightData failed";
    delete[] tmp_weight_data;
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return lite::RET_ERROR;
  }
  auto weight_data = reinterpret_cast<float *>(weight_tensor->data_c());
  if (CheckPrimitiveType(conv_node, prim::kPrimMatMul)) {
    GenerateNewWeightMatmul(tmp_weight_data, weight_data, trans_scale, weight_shape_size, kernel_num);
  } else if (CheckPrimitiveType(conv_node, prim::kPrimFullConnection) && !is_depth_wise) {
    GenerateNewWeightFullConnection(tmp_weight_data, trans_scale, weight_tensor, kernel_num);
  }
  auto ret = memcpy_s(weight_data, data_size, tmp_weight_data, data_size);
  delete[] tmp_weight_data;
  if (ret != EOK) {
    MS_LOG(ERROR) << "memcpy error: " << ret;
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
     
}

void MatmulBatchNormFusion::CalNewBiasTensor(float *bias_data, int kernel_num, bool bias_flag, const float *trans_scale,
                                           const float *trans_bias) {
  MS_ASSERT(bias_data != nullptr);
  MS_ASSERT(trans_bias != nullptr);
  MS_ASSERT(trans_scale != nullptr);
  if (bias_flag) {
    auto tmp_bias_data = new (std::nothrow) float[kernel_num];
    if (tmp_bias_data == nullptr) {
      MS_LOG(ERROR) << "tensor_data is nullptr";
      return;
    }
    if (memset_s(tmp_bias_data, kernel_num * sizeof(float), 0, kernel_num * sizeof(float)) != EOK) {
      MS_LOG(ERROR) << "memset bias data failed";
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
      delete[] tmp_bias_data;
      return;
    }
    for (int i = 0; i < kernel_num; i++) {
      tmp_bias_data[i] = bias_data[i] * trans_scale[i] + trans_bias[i];
    }

    auto ret = memcpy_s(bias_data, kernel_num * sizeof(float), tmp_bias_data, kernel_num * sizeof(float));
    delete[] tmp_bias_data;
    if (ret != EOK) {
      MS_LOG(ERROR) << "memcpy error: " << ret;
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
      return;
    }
  } else {
    if (memset_s(bias_data, kernel_num * sizeof(float), 0, kernel_num * sizeof(float)) != EOK) {
      MS_LOG(ERROR) << "memset bias data failed";
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
      return;
    }
    auto ret = memcpy_s(bias_data, kernel_num * sizeof(float), trans_bias, kernel_num * sizeof(float));
    if (ret != EOK) {
      MS_LOG(ERROR) << "memcpy error: " << ret;
      lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_MEMORY_FAILED);
    }
  }
}

bool MatmulBatchNormFusion::IsVariableWeightConv(const CNodePtr &conv_node) const {
  MS_ASSERT(conv_node != nullptr);
  MS_ASSERT(conv_node->inputs().size() >= kConvNoBiasLen);
  auto conv_weight_node = conv_node->input(kConvWeightIndex);
  bool is_value_node = conv_weight_node->isa<ValueNode>();
  auto conv_weight_param =
    conv_weight_node->isa<Parameter>() ? conv_weight_node->cast<ParameterPtr>()->default_param() : nullptr;
  return !is_value_node && conv_weight_param == nullptr;
}
VectorRef MatmulBatchNormFusion::DefineFcBnPattern() const {
  auto is_fc = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimFullConnection>); 
  MS_CHECK_TRUE_RET(is_fc != nullptr, {});
  auto is_bn = std::make_shared<CondVar>(IsBatchNode);
  MS_CHECK_TRUE_RET(is_bn != nullptr, nullptr);
  auto is_param_bn_mean = std::make_shared<CondVar>(IsParamNode);
  MS_CHECK_TRUE_RET(is_param_bn_mean != nullptr, nullptr);
  auto is_param_bn_var = std::make_shared<CondVar>(IsParamNode);
  MS_CHECK_TRUE_RET(is_param_bn_var != nullptr, nullptr);
  auto is_seq_var = std::make_shared<SeqVar>();
  MS_CHECK_TRUE_RET(is_seq_var != nullptr, nullptr);
  return VectorRef({is_bn, is_fc, is_param_bn_mean, is_param_bn_var, is_seq_var});
}

VectorRef MatmulBatchNormFusion::DefineMatmulBnPattern() const {
  auto is_matmul = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimMatMul>); 
  MS_CHECK_TRUE_RET(is_matmul != nullptr, {});
  auto is_bn = std::make_shared<CondVar>(IsBatchNode);
  MS_CHECK_TRUE_RET(is_bn != nullptr, nullptr);
  auto is_param_bn_mean = std::make_shared<CondVar>(IsParamNode);
  MS_CHECK_TRUE_RET(is_param_bn_mean != nullptr, nullptr);
  auto is_param_bn_var = std::make_shared<CondVar>(IsParamNode);
  MS_CHECK_TRUE_RET(is_param_bn_var != nullptr, nullptr);
  auto is_seq_var = std::make_shared<SeqVar>();
  MS_CHECK_TRUE_RET(is_seq_var != nullptr, nullptr);
  return VectorRef({is_bn, is_matmul, is_param_bn_mean, is_param_bn_var, is_seq_var});
}

std::unordered_map<std::string, VectorRef> MatmulBatchNormFusion::DefinePatterns() const {
  std::unordered_map<std::string, VectorRef> patterns;
  patterns["PadFcBnPatternName"] = DefineFcBnPattern();
  patterns["PadMatmulBnPatternName"] = DefineMatmulBnPattern();
  return patterns;
}

const AnfNodePtr MatmulBatchNormFusion::Process(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                              const EquivPtr &) const {
  MS_CHECK_TRUE_RET(func_graph != nullptr, nullptr);
  MS_CHECK_TRUE_RET(node != nullptr, nullptr);
  // bn node means scale,bn
  auto bn_node = node->cast<CNodePtr>();
  if (bn_node == nullptr || bn_node->size() < kInputSizeTwo) {
    return nullptr;
  }
  if (IsMarkedTrainOp(bn_node)) {
    return nullptr;
  }

  auto pre_node = bn_node->input(1);
  auto pre_cnode = pre_node->cast<CNodePtr>();
  auto pre_weight_node = pre_cnode->input(kConvWeightIndex);
  if(!pre_weight_node->isa<Parameter>()) {
    MS_LOG(ERROR)<< pre_cnode->fullname_with_scope()<<"'s weight is not paramter. Fusion failed";
    return nullptr;
  }
  if (pre_cnode == nullptr || IsMultiOutputTensors(func_graph, pre_cnode) || IsVariableWeightConv(pre_cnode)) {
    return nullptr;
  }
  if (IsMarkedTrainOp(pre_cnode)) {
    return nullptr;
  }
  auto abstr = bn_node->abstract();
  int kernel_nums = GetOutChannels(bn_node);
  if (kernel_num <= 0) {
    MS_LOG(ERROR)  << "Unsupported fusion node, " << bn_node->DebugString();
    lite::ReturnCode::GetSingleReturnCode()->UpdateReturnCode(lite::RET_INVALID_OP_ATTR);
    return nullptr;
  }

  auto trans_scale = new (std::nothrow) float[kernel_nums];
  if (trans_scale == nullptr) {
    MS_LOG(ERROR) << "tensor_data is nullptr";
    return nullptr;
  }
  auto trans_bias = new (std::nothrow) float[kernel_nums];
  if (trans_bias == nullptr) {
    MS_LOG(ERROR) << "tensor_data is nullptr";
    delete[] trans_scale;
    return nullptr;
  }
  GenTransParam(bn_node, kernel_nums, trans_scale, trans_bias);
  if (GenNewMatmulTensor(func_graph, fc_node, kernel_nums, trans_scale, trans_bias) != lite::RET_OK) {
    MS_LOG(WARNING) << "generate a new weight tensor failed.";
    delete[] trans_bias;
    delete[] trans_scale;
    return nullptr;
  }
  delete[] trans_bias;
  delete[] trans_scale;
  pre_node->set_abstract(abstr);
  return pre_node;
}
}  // namespace mindspore::opt
