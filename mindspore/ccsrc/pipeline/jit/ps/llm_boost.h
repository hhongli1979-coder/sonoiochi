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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_PS_LLM_BOOST_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_PS_LLM_BOOST_H_

#include <iostream>
#include <vector>
#include <string>
#include <memory>
#include <future>
#include <mutex>
#include <utility>
#include <functional>
#include "pybind11/pybind11.h"
#include "include/common/visible.h"
#include "plugin/factory/ms_factory.h"
#include "mindspore/core/ir/tensor.h"
#include "include/backend/visible.h"
// #include "backend/operator/boost_base_model.h"
#include "plugin/device/ascend/optimizer/boost_model.h"
namespace mindspore {
namespace pipeline {
class COMMON_EXPORT LLMBoostBinder {
 public:
  explicit LLMBoostBinder(const std::string &record_name);
  ~LLMBoostBinder() = default;

  int init(const pybind11::dict &dict);
  int set_weights(const pybind11::dict &dict);
  int add_flags(const bool &is_first_iteration, const bool &training);
  std::vector<mindspore::tensor::TensorPtr> forward(const pybind11::list &inputs);

 private:
  std::shared_ptr<kernel::BoostBaseModel> impl_;
  std ::string model_name_;
};
}  // namespace pipeline
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_PS_LLM_BOOST_H_
