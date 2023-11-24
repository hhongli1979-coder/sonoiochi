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

#include "extendrt/delegate/ascend_ge/update_weight.h"
#include <string>
#include "tools/common/string_util.h"
#include "mindspore/core/ir/manager.h"
namespace mindspore {
namespace {
constexpr float kNumMicrosecondToMillisecond = 1000.0;
}

bool UpdateWeight::IsMatchName(const std::string &cnode_name, const std::string &param_name) {
  if (find(constant_cnode_name_.begin(), constant_cnode_name_.end(), cnode_name) != constant_cnode_name_.end()) {
    MS_LOG(DEBUG) << "cnode name: " << cnode_name << ", param name: " << param_name;
    return true;
  }
  return false;
}

bool UpdateWeight::ParseUpdateWeightConfig(const std::string &names_str) {
  MS_LOG(DEBUG) << "names str: " << names_str;
  constant_cnode_name_ = mindspore::lite::SplitStringToVector(names_str, ',');
  if (constant_cnode_name_.empty()) {
    MS_LOG(ERROR) << "split name is empty, name str is: " << names_str;
    return false;
  }
  return true;
}

std::vector<std::string> UpdateWeight::GetVariableParamsName(const FuncGraphPtr &anf_graph) {
  MS_CHECK_TRUE_RET(anf_graph != nullptr, {});
  std::vector<std::string> variables_name = {};
  auto manager = Manage(anf_graph);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return {};
  }
  for (auto &anf_node : anf_graph->parameters()) {
    auto para = anf_node->cast<ParameterPtr>();
    MS_CHECK_TRUE_RET(para != nullptr, {});
    auto para_name = para->fullname_with_scope();
    auto all_node_users = manager->node_users();
    auto node_users = all_node_users[anf_node];
    if (node_users.size() != 1) {
      MS_LOG(INFO) << "param shared.";
      continue;
    }
    for (auto &node_user : node_users) {
      auto post_node = node_user.first;
      auto cnode_name = post_node->fullname_with_scope();
      if (!IsMatchName(cnode_name, para_name)) {
        continue;
      }
      variables_name.push_back(para_name);
      if (param_name_to_cnode_name_.find(para_name) != param_name_to_cnode_name_.end()) {
        MS_LOG(WARNING) << "parameter node name can already be found";
        return {};
      }
      param_name_to_cnode_name_[para_name] = cnode_name;
      if (para->has_default()) {
        auto value = para->default_param();
        auto tensor = value->cast<std::shared_ptr<tensor::Tensor>>();
        if (ori_constant_tensors_.find(cnode_name) != ori_constant_tensors_.end()) {
          MS_LOG(WARNING) << "cnode node name can already be found";
          return {};
        }
        ori_constant_tensors_[cnode_name] = tensor;
      }
    }
  }
  MS_LOG(INFO) << "variable size: " << variables_name.size()
               << ", original constant tensor size: " << ori_constant_tensors_.size();
  return variables_name;
}

std::shared_ptr<tensor::Tensor> UpdateWeight::CalculateNewTensor(const std::shared_ptr<tensor::Tensor> &ori_tensor,
                                                                 const std::shared_ptr<tensor::Tensor> &weight_tensor) {
  MS_CHECK_TRUE_RET(ori_tensor != nullptr, nullptr);
  MS_CHECK_TRUE_RET(weight_tensor != nullptr, nullptr);
  if (ori_tensor->data_type() != kNumberTypeFloat32 || weight_tensor->data_type() != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "weight updates only support float32 data.";
    return nullptr;
  }
  if (ori_tensor->ElementsNum() != weight_tensor->ElementsNum()) {
    MS_LOG(ERROR) << "The size of the original tensor and the weight that needs to be updated must be the same";
    return nullptr;
  }
  float *ori_data_ptr = static_cast<float *>(ori_tensor->data_c());
  MS_CHECK_TRUE_RET(ori_data_ptr != nullptr, nullptr);
  float *weight_data_ptr = static_cast<float *>(weight_tensor->data_c());
  MS_CHECK_TRUE_RET(weight_data_ptr != nullptr, nullptr);

  for (auto i = 0; i < ori_tensor->ElementsNum(); i++) {
    float weight_data = weight_data_ptr[i];
    weight_data_ptr[i] = ori_data_ptr[i] + weight_data;
  }
  auto new_tensor =
    std::make_shared<tensor::Tensor>(ori_tensor->data_type(), ori_tensor->shape(),
                                     static_cast<float *>(weight_data_ptr), ori_tensor->DataSize() * sizeof(float));
  if (new_tensor == nullptr) {
    MS_LOG(ERROR) << "create tensor failed.";
    return nullptr;
  }
  new_tensor->set_name(ori_tensor->name());
  return new_tensor;
}

bool UpdateWeight::UpdateConstantTensorData(const std::vector<std::vector<std::shared_ptr<tensor::Tensor>>> &weights,
                                            std::vector<std::vector<std::shared_ptr<tensor::Tensor>>> *new_weights) {
  if (new_weights == nullptr) {
    MS_LOG(ERROR) << "new_weight_tensors is nullptr.";
    return false;
  }
  auto time1 = lite::GetTimeUs();
  for (auto &weight : weights) {
    std::vector<std::shared_ptr<tensor::Tensor>> new_weight_tensors;
    if (weight.size() != ori_constant_tensors_.size()) {
      MS_LOG(ERROR) << "The number of weight tensors that need to be updated must be the same as the number of weights "
                       "to be updated, weights size: "
                    << weights.size() << ", eed to be updated size: " << ori_constant_tensors_.size();
      return false;
    }
    std::map<std::string, std::shared_ptr<tensor::Tensor>> weights_pairs;
    for (auto tensor : weight) {
      MS_CHECK_TRUE_RET(weight != nullptr, false);
      weights_pairs[tensor->name()] = tensor;
    }
    for (auto &name : init_data_names_) {
      auto cnode_name = param_name_to_cnode_name_[name];
      if (ori_constant_tensors_.find(cnode_name) == ori_constant_tensors_.end() ||
          weights_pairs.find(cnode_name) == weights_pairs.end()) {
        MS_LOG(ERROR) << "can not find tensor.";
        return false;
      }
      auto ori_tensor = ori_constant_tensors_[cnode_name];
      auto weight_tensor = weights_pairs[cnode_name];
      auto new_tensor = CalculateNewTensor(ori_tensor, weight_tensor);
      if (new_tensor == nullptr) {
        MS_LOG(ERROR) << "tensor is nullptr.";
        return false;
      }
      new_weight_tensors.push_back(new_tensor);
    }
    new_weights->push_back(new_weight_tensors);
  }
  auto time2 = lite::GetTimeUs();
  MS_LOG(INFO) << "Calculate update tensor time: " << (time2 - time1) / kNumMicrosecondToMillisecond << " ms";
  return true;
}
}  // namespace mindspore
