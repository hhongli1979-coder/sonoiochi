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
namespace pipeline {
TransformerBoost::TransformerBoost(const std::string &boost_type, const std::string &model_name) {
  model_name_ = model_name;
  MS_LOG(INFO) << "Create TransformerBoost, boost type: " << boost_type << ", model_name: " << model_name;
  builder_ = kernel::Factory<kernel::BoostBaseBuilder>::Instance().Create(boost_type);
  if (builder_ == nullptr) {
    MS_LOG(EXCEPTION) << "Get Boost Builder For " << boost_type << " failed";
  }
}

int64_t TransformerBoost::Init(const std::string &param) {
  impl_ = builder_->BuildModel(model_name_);
  if (impl_ == nullptr) {
    MS_LOG(EXCEPTION) << "Build Boost Model Failed";
  }
  return impl_->Init(param);
}

std::vector<tensor::TensorPtr> TransformerBoost::Forward(const std::vector<tensor::TensorPtr> &inputs,
                                                         const std::string &param) {
  MS_LOG(INFO) << "TransformerBoost forward";
  return impl_->Forward(inputs, param);
}

int64_t TransformerBoost::SetKVCache(const std::vector<tensor::TensorPtr> &msKCacheTensors,
                                     const std::vector<tensor::TensorPtr> &msVCacheTensors) {
  MS_LOG(INFO) << "TransformerBoost set kv_cache";
  return impl_->SetKVCache(msKCacheTensors, msVCacheTensors);
}

int64_t TransformerBoost::SetWeight(const std::vector<tensor::TensorPtr> &weights) {
  MS_LOG(INFO) << "TransformerBoost set_weights";
  return impl_->SetWeight(weights);
}
}  // namespace pipeline
}  // namespace mindspore
