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

#ifndef MINDSPORE_CCSRC_PIPELINE_JIT_PS_TRANSFORMER_BOOST_H_
#define MINDSPORE_CCSRC_PIPELINE_JIT_PS_TRANSFORMER_BOOST_H_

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
#include "backend/operator/boost_base_builder.h"

namespace mindspore {
namespace transformer_boost {
class COMMON_EXPORT TransformerBoost {
 public:
  explicit TransformerBoost(const std::string &model_name);
  ~TransformerBoost() = default;

  void init(const pybind11::list &weights);
  void forward(const pybind11::list &inputs, const pybind11::list &outputs);

 private:
  std::shared_ptr<kernel::BoostBaseModel> impl_;
  std::shared_ptr<kernel::BoostBaseBuilder> builder_;
  std::string model_name_;
};
}  // namespace transformer_boost
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PIPELINE_JIT_PS_TRANSFORMER_BOOST_H_
