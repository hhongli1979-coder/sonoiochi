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

#include "pipeline/transformer_boost/transformer_boost.h"

namespace mindspore {
namespace transformer_boost {
TransformerBoost::TransformerBoost(const std::string &model_name) {
  model_name_ = model_name;
  auto boost_type = "ATB_BOOST";
  builder_ = kernel::Factory<kernel::BoostBaseBuilder>::Instance().Create(boost_type);
  if (builder_ == nullptr) {
    MS_LOG(EXCEPTION) << "Get Boost Builder For " << boost_type << " failed";
  }
}

void TransformerBoost::init(const pybind11::list &py_weights) {
  MS_LOG(INFO) << "TransformerBoost::init";
  impl_ = builder_->BuildModel(model_name_);
  if (impl_ == nullptr) {
    MS_LOG(EXCEPTION) << "Build Boost Model Failed";
  }
  std::vector<mindspore::tensor::TensorPtr> weights;
  impl_->init(weights);
}

void TransformerBoost::forward(const pybind11::list &py_inputs, const pybind11::list &py_outputs) {
  MS_LOG(INFO) << "TransformerBoost::forward";
  std::vector<mindspore::tensor::TensorPtr> inputs, outputs;
  impl_->forward(inputs, outputs);
}
}  // namespace transformer_boost
}  // namespace mindspore
