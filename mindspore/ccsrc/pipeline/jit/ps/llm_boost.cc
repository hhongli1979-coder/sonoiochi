/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include <map>
#include <tuple>
#include "pipeline/jit/ps/llm_boost.h"

namespace mindspore {
namespace pipeline {
LLMBoostBinder::LLMBoostBinder(const std::string &model_name) { model_name_ = model_name; }

int LLMBoostBinder::init(const pybind11::dict &dict) {
  enum dtype_e { VAL_INT, VAL_FLOAT };
  mindspore::kernel::llama_data data;
  std::map<std::string, std::tuple<dtype_e, void *>> keys = {
    {"batch_size", {VAL_INT, &data.batch_size}},   {"seq_length", {VAL_INT, &data.seq_length}},
    {"hidden_size", {VAL_INT, &data.hidden_size}}, {"num_layers", {VAL_INT, &data.num_layers}},
    {"num_heads", {VAL_INT, &data.num_heads}},     {"vocab_size", {VAL_INT, &data.vocab_size}},
    {"multiple_of", {VAL_INT, &data.multiple_of}}, {"rms_norm_eps", {VAL_FLOAT, &data.rms_norm_eps}},
    {"n_kv_heads", {VAL_INT, &data.kv_head_num}}};

  for (auto &item : dict) {
    auto str = std::string(pybind11::str(item.first));
    auto tup = keys.find(str);
    if (tup != keys.end()) {
      auto [dtype, value] = tup->second;
      if (!item.second.is_none()) {
        switch (dtype) {
          case VAL_INT: {
            int val = item.second.cast<int>();
            *static_cast<int *>(value) = val;
            std::cout << "LLMBoostBinder::init got:" << str << ", value:" << val << std::endl;
            break;
          }
          case VAL_FLOAT: {
            float val = item.second.cast<float>();
            *static_cast<float *>(value) = val;
            break;
          }
        }
      }
    }
  }
  if (data.kv_head_num == 0) {
    data.kv_head_num = data.num_heads;
  }
  impl_ = kernel::Factory<kernel::BoostBaseModel>::Instance().Create("llama");
  if (impl_ == nullptr) {
    MS_LOG(ERROR) << "impl_ is not initialize";
    return -1;
  }
  impl_->init_data(data);
  return 0;
}

int LLMBoostBinder::set_weights(const pybind11::dict &dict) {
  std::cout << " enter set weights" << std::endl;
  std::map<std::string, mindspore::tensor::TensorPtr> weight_map;
  for (auto &item : dict) {
    auto str = std::string(pybind11::str(item.first));
    auto obj = item.second;
    auto tensor = obj.cast<mindspore::tensor::TensorPtr>();
    weight_map[str] = tensor;
  }
  if (impl_ == nullptr) {
    MS_LOG(ERROR) << "boost is not initialize";
  } else {
    impl_->set_weight(weight_map);
  }
  return 0;
}

int LLMBoostBinder::add_flags(const bool &is_first_iteration, const bool &training) {
  impl_->add_flags(is_first_iteration, training);
  return 0;
}

std::vector<mindspore::tensor::TensorPtr> LLMBoostBinder::forward(const pybind11::list &inputs) {
  std::vector<tensor::TensorPtr> vec;
  for (auto &t : inputs) {
    auto tensor = t.cast<mindspore::tensor::TensorPtr>();
    vec.push_back(tensor);
  }
  auto out_vec = impl_->forward(vec);
  return out_vec;
}
}  // namespace pipeline
}  // namespace mindspore
