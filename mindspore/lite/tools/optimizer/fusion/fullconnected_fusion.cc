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

#include "tools/optimizer/fusion/fullconnected_fusion.h"
#include <memory>
#include <vector>
#include "tools/common/tensor_util.h"
#include "ops/fusion/full_connection.h"
#include "ops/fusion/conv2d_fusion.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/quant_param_holder.h"
#include "nnacl/op_base.h"

namespace mindspore::opt {
namespace {
constexpr size_t kFcWeightIndex = 2;
constexpr size_t kFcBiasIndex = 3;
constexpr size_t kFcNoBiasLen = 3;
constexpr size_t kFcWithBiasLen = 4;

template <typename T>
void Segmm(bool transb, T *A, T *B, T *bias, T *C, int M, int N, int K) {
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      T value = 0;
      for (int z = 0; z < K; z++) {
        if (transb) {
          value += A[i * K + z] * B[j * K + z];
        } else {
          value += A[i * K + z] * B[z * N + j];
        }
      }
      if (bias != nullptr) {
        value += bias[i * N + j];
      }
      C[i * N + j] = value;
    }
  }
}

void ScaleMatrix(float *A, float alpha, float beta, float *C, int m, int n) {
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      C[i * n + j] = alpha * A[i * n + j] + beta;
    }
  }
}

int GetParameterTensor(const AnfNodePtr &node, std::shared_ptr<tensor::Tensor> *tensor, std::vector<int64_t> *shape) {
  MS_CHECK_TRUE_RET(node != nullptr, RET_ERROR);
  if (!node->isa<Parameter>()) {
    MS_LOG(ERROR) << "node is not parameter";
    return RET_ERROR;
  }

  auto param = node->cast<ParameterPtr>()->default_param();
  MS_CHECK_TRUE_RET(param != nullptr, RET_ERROR);
  *tensor = std::dynamic_pointer_cast<tensor::Tensor>(param);
  *shape = (*tensor)->shape();
  return RET_OK;
}

int CalNewCnodeScale(const AnfNodePtr &curr_weight_node, const AnfNodePtr &prev_weight_node) {
  std::shared_ptr<tensor::Tensor> curr_weight_tensor;
  std::vector<int64_t> curr_tensor_shape;
  auto ret = GetParameterTensor(curr_weight_node, &curr_weight_tensor, &curr_tensor_shape);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "get parameter failed";
    return ret;
  }
  auto curr_weight_data = reinterpret_cast<float *>(curr_weight_tensor->data_c());
  MS_LOG(INFO) << "curr_tensor_shape:" << curr_tensor_shape;

  std::shared_ptr<tensor::Tensor> prev_weight_tensor;
  std::vector<int64_t> prev_tensor_shape;
  ret = GetParameterTensor(prev_weight_node, &prev_weight_tensor, &prev_tensor_shape);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "get parameter failed";
    return ret;
  }
  auto prev_weight_data = reinterpret_cast<float *>(prev_weight_tensor->data_c());
  MS_LOG(INFO) << "curr_tensor_shape:" << prev_tensor_shape;

  if (curr_tensor_shape.size() != 2 || prev_tensor_shape.size() != 2 || curr_tensor_shape[1] != prev_tensor_shape[0]) {
    MS_LOG(ERROR) << "previous fullconnection node shape don't match with current node";
    return RET_ERROR;
  }

  std::vector<int64_t> new_shape{curr_tensor_shape[0], prev_tensor_shape[1]};
  float *new_weight_data = new float[curr_tensor_shape[0] * prev_tensor_shape[1]];
  memset(new_weight_data, 0, curr_tensor_shape[0] * prev_tensor_shape[1] * sizeof(float));
  Segmm<float>(false, curr_weight_data, prev_weight_data, nullptr, new_weight_data, curr_tensor_shape[0],
               prev_tensor_shape[1], curr_tensor_shape[1]);
  MS_LOG(INFO) << "create new_shape:" << new_shape;
  auto parameter_node = curr_weight_node->cast<ParameterPtr>();
  auto tensor_info =
    lite::CreateTensorInfo(new_weight_data, curr_tensor_shape[0] * prev_tensor_shape[1] * sizeof(float), new_shape,
                           curr_weight_tensor->data_type());
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "create tensor info failed";
    return RET_ERROR;
  }

  ret = lite::InitParameterFromTensorInfo(parameter_node, tensor_info);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "failed to initialize parameter from tensor info";
    return ret;
  }

  delete[] new_weight_data;
  parameter_node->set_name(curr_weight_node->fullname_with_scope() + "_fusion");
  return RET_OK;
}

int CalNewCnodeBias(const AnfNodePtr &curr_weight_node, const AnfNodePtr &curr_bias_node,
                    const AnfNodePtr &prev_bias_node) {
  std::shared_ptr<tensor::Tensor> prev_bias_tensor;
  std::vector<int64_t> prev_bias_shape;
  auto ret = GetParameterTensor(prev_bias_node, &prev_bias_tensor, &prev_bias_shape);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "get parameter failed";
    return ret;
  }
  auto prev_bias_data = reinterpret_cast<float *>(prev_bias_tensor->data_c());
  MS_LOG(INFO) << "prev_bias_tensor:" << prev_bias_tensor;

  std::shared_ptr<tensor::Tensor> curr_bias_tensor;
  std::vector<int64_t> curr_bias_shape;
  ret = GetParameterTensor(curr_bias_node, &curr_bias_tensor, &curr_bias_shape);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "get parameter failed";
    return ret;
  }
  auto curr_bias_data = reinterpret_cast<float *>(curr_bias_tensor->data_c());
  MS_LOG(INFO) << "curr_tensor_shape:" << curr_bias_shape;

  std::shared_ptr<tensor::Tensor> curr_weight_tensor;
  std::vector<int64_t> curr_weight_shape;
  ret = GetParameterTensor(curr_weight_node, &curr_weight_tensor, &curr_weight_shape);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "get parameter failed";
    return ret;
  }
  auto curr_weight_data = reinterpret_cast<float *>(curr_weight_tensor->data_c());
  MS_LOG(INFO) << "curr_tensor_shape:" << curr_weight_shape;

  // bias = curr_weight * prev_bias + curr_bias
  int raw = prev_bias_shape.size() == 1 ? 1 : prev_bias_shape[0];
  Segmm<float>(true, prev_bias_data, curr_weight_data, curr_bias_data, curr_bias_data, raw, curr_weight_shape[0],
               curr_weight_shape[1]);
  auto parameter_node = curr_bias_node->cast<ParameterPtr>();
  parameter_node->set_name(curr_bias_node->fullname_with_scope() + "_fusion");
  return RET_OK;
}

int CalFcCnodeNewParameters(const AnfNodePtr &alpha_node, const AnfNodePtr &beta_node,
                            const AnfNodePtr &prev_weight_node, const AnfNodePtr &prev_bias_node) {
  std::shared_ptr<tensor::Tensor> prev_weight_tensor;
  std::vector<int64_t> prev_tensor_shape;
  auto ret = GetParameterTensor(prev_weight_node, &prev_weight_tensor, &prev_tensor_shape);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "get parameter failed";
    return ret;
  }
  auto prev_weight_data = reinterpret_cast<float *>(prev_weight_tensor->data_c());
  //  MS_LOG(INFO) << "curr_tensor_shape:" << prev_tensor_shape;

  auto alpha_param = alpha_node->cast<ParameterPtr>()->default_param();
  MS_CHECK_TRUE_RET(alpha_param != nullptr, RET_ERROR);
  auto alpha_tensor = std::dynamic_pointer_cast<tensor::Tensor>(alpha_param);
  auto alpha = reinterpret_cast<float *>(alpha_tensor->data_c());
  ScaleMatrix(prev_weight_data, *alpha, 0, prev_weight_data, prev_tensor_shape[0], prev_tensor_shape[1]);

  auto beta_param = beta_node->cast<ParameterPtr>()->default_param();
  MS_CHECK_TRUE_RET(beta_param != nullptr, RET_ERROR);
  auto beta_tensor = std::dynamic_pointer_cast<tensor::Tensor>(beta_param);
  auto beta = reinterpret_cast<float *>(beta_tensor->data_c());

  std::shared_ptr<tensor::Tensor> prev_bias_tensor;
  std::vector<int64_t> prev_bias_shape;
  ret = GetParameterTensor(prev_bias_node, &prev_bias_tensor, &prev_bias_shape);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "get parameter failed";
    return ret;
  }
  auto prev_bias_data = reinterpret_cast<float *>(prev_bias_tensor->data_c());
  ScaleMatrix(prev_bias_data, *alpha, *beta, prev_bias_data, prev_tensor_shape[0], prev_tensor_shape[1]);
  return RET_OK;
}

template <typename T>
bool QuantParameterNode(const PrimitiveCPtr &primitive_c) {
  //  auto prim = utils::cast<std::shared_ptr<mindspore::ops::FullConnection>>(primitive_c);
  auto prim = utils::cast<T>(primitive_c);
  MS_CHECK_TRUE_RET(prim != nullptr, false);
  auto quant_attr = prim->GetAttr("quant_params");
  if (quant_attr != nullptr) {
    auto quant_param_holder = quant_attr->cast<lite::QuantParamHolderPtr>();
    MS_CHECK_TRUE_RET(quant_param_holder != nullptr, false);
    auto quant_params = quant_param_holder->get_input_quant_params();
    bool is_quant = std::any_of(quant_params.begin(), quant_params.end(), [](std::vector<schema::QuantParamT> &params) {
      return !params.empty() && params.front().inited;
    });
    if (is_quant) {
      return true;
    }
  }
  return false;
}

bool IsPrimitiveProper(const CNodePtr &curr_fc_cnode, const CNodePtr &prev_fc_cnode) {
  MS_CHECK_TRUE_RET(curr_fc_cnode != nullptr, false);
  MS_CHECK_TRUE_RET(prev_fc_cnode != nullptr, false);
  auto prev_primc = GetValueNode<PrimitiveCPtr>(prev_fc_cnode->input(0));  // previous fc primitive
  MS_CHECK_TRUE_RET(prev_primc != nullptr, false);
  if (QuantParameterNode<std::shared_ptr<mindspore::ops::FullConnection>>(prev_primc)) {
    MS_LOG(INFO) << prev_fc_cnode->fullname_with_scope() << "is quant node";
    return false;
  }

  if (CheckPrimitiveType(prev_fc_cnode, prim::kPrimFullConnection)) {
    auto pre_fc_weight_node = prev_fc_cnode->input(kFcWeightIndex);
    if (!pre_fc_weight_node->isa<Parameter>()) {
      MS_LOG(INFO) << pre_fc_weight_node->fullname_with_scope() << "'s weight is not parameter";
      return false;
    }
    auto primc = utils::cast<std::shared_ptr<mindspore::ops::FullConnection>>(prev_primc);
    MS_ASSERT(primc != nullptr);
    if (primc->GetAttr(ops::kActivationType) != nullptr) {
      auto activate_type = primc->get_activation_type();
      if (activate_type != NO_ACTIVATION) {
        MS_LOG(INFO) << pre_fc_weight_node->fullname_with_scope() << " has activation operator";
        return false;
      }
    }
  }

  auto curr_primc = GetValueNode<PrimitiveCPtr>(curr_fc_cnode->input(0));  // previous fc primitive
  MS_CHECK_TRUE_RET(curr_primc != nullptr, false);
  if (QuantParameterNode<std::shared_ptr<mindspore::ops::FullConnection>>(curr_primc)) {
    MS_LOG(INFO) << curr_fc_cnode->fullname_with_scope() << "is quant node";
    return false;
  }
  if (CheckPrimitiveType(curr_fc_cnode, prim::kPrimFullConnection)) {
    auto fc_weight_node = curr_fc_cnode->input(kFcWeightIndex);
    if (!fc_weight_node->isa<Parameter>()) {
      MS_LOG(INFO) << curr_fc_cnode->fullname_with_scope() << "'s weight is not parameter";
      return false;
    }
  }
  return true;
}
}  // namespace

VectorRef FullConnectedFusion::DefineFcFcPattern() const {
  auto is_fc1 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimFullConnection>);
  MS_CHECK_TRUE_RET(is_fc1 != nullptr, {});
  auto is_fc2 = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimFullConnection>);
  MS_CHECK_TRUE_RET(is_fc2 != nullptr, {});
  auto is_seq_var = std::make_shared<SeqVar>();
  MS_CHECK_TRUE_RET(is_seq_var != nullptr, {});
  return VectorRef({is_fc1, is_fc2, is_seq_var});
}

VectorRef FullConnectedFusion::DefineFcScalePattern() const {
  auto is_fc = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimFullConnection>);
  MS_CHECK_TRUE_RET(is_fc != nullptr, {});
  auto is_scale = std::make_shared<CondVar>(IsSpecifiedNode<&prim::kPrimScaleFusion>);
  MS_CHECK_TRUE_RET(is_scale != nullptr, {});
  //  auto is_param = std::make_shared<CondVar>(IsParamNode);
  //  MS_CHECK_TRUE_RET(is_param != nullptr, {});
  auto is_seq_var = std::make_shared<SeqVar>();
  MS_CHECK_TRUE_RET(is_seq_var != nullptr, {});
  VectorRef fc_scale_ref = VectorRef({is_fc, is_scale, is_seq_var});
  return fc_scale_ref;
}

std::unordered_map<std::string, VectorRef> FullConnectedFusion::DefinePatterns() const {
  std::unordered_map<std::string, VectorRef> patterns;
  patterns["FcFcPatternName"] = DefineFcFcPattern();
  patterns["FcScalePatternName"] = DefineFcScalePattern();
  return patterns;
}

AnfNodePtr FullConnectedFusion::Process(const std::string &pattern_name, const FuncGraphPtr &func_graph,
                                        const AnfNodePtr &node, const EquivPtr &) const {
  if (func_graph == nullptr || node == nullptr) {
    return nullptr;
  }

  auto curr_cnode = node->cast<CNodePtr>();
  if (curr_cnode == nullptr || curr_cnode->size() < kInputSizeTwo) {
    return nullptr;
  }
  if (IsMarkedTrainOp(curr_cnode)) {
    return nullptr;
  }

  auto prev_fc_node = curr_cnode->input(1);
  auto prev_fc_cnode = prev_fc_node->cast<CNodePtr>();
  if (prev_fc_cnode == nullptr || IsMultiOutputTensors(func_graph, prev_fc_cnode) ||
      !IsPrimitiveProper(curr_cnode, prev_fc_cnode)) {
    return nullptr;
  }
  if (IsMarkedTrainOp(prev_fc_cnode)) {
    return nullptr;
  }

  auto curr_weight_node = curr_cnode->input(2);
  auto prev_weight_node = prev_fc_cnode->input(2);
  auto curr_bias_node = curr_cnode->input(3);
  auto prev_bias_node = prev_fc_cnode->input(3);

  // delete prev_fc_cnode
  auto manager = func_graph->manager();
  if (pattern_name == "FcFcPatternName") {
    CalNewCnodeBias(curr_weight_node, curr_bias_node, prev_bias_node);
    CalNewCnodeScale(curr_weight_node, prev_weight_node);
    (void)manager->Replace(prev_fc_cnode, prev_fc_cnode->input(1));
  } else {
    CalFcCnodeNewParameters(curr_weight_node, curr_bias_node, prev_weight_node, prev_bias_node);
    (void)manager->Replace(curr_cnode, curr_cnode->input(1));
  }
  MS_LOG(INFO) << curr_cnode->fullname_with_scope() << " fusion success";
  return nullptr;
}
}  // namespace mindspore::opt
