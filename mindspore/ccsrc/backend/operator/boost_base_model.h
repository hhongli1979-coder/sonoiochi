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
#ifndef MINDSPORE_CCSRC_BACKEND_OPERATE_BOOST_BASE_MODEL_H_
#define MINDSPORE_CCSRC_BACKEND_OPERATE_BOOST_BASE_MODEL_H_
#include <optional>
#include <vector>
#include "plugin/factory/ms_factory.h"
#include "mindspore/core/ir/tensor.h"
#include "include/backend/visible.h"
namespace mindspore {
namespace kernel {
class BACKEND_EXPORT BoostBaseModel {
 public:
  BoostBaseModel(const std::string &model_name) : model_name_(model_name) {};
  ~BoostBaseModel() = default;
  virtual void init(const std::vector<tensor::TensorPtr> &weight) = 0;
  virtual void forward(const std::vector<tensor::TensorPtr> &input, const std::vector<tensor::TensorPtr> &output) = 0;

 protected:
  std::string model_name_;
  // std::string model_type_;
};

#define MS_BOOST_MODEL_FACTORY_REG(NAME, DERIVE) MS_KERNEL_FACTORY_REG(BoostBaseModel, NAME, DERIVE)
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATE_OPS_FRONT_INFER_FUNCTION_H_
