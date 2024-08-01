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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_PYBOOST_OP_LAYERNORMGRADEXT_H_
#define MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_PYBOOST_OP_LAYERNORMGRADEXT_H_

#include "kernel/common/pyboost/op_runner.h"
#include "kernel/common/pyboost/op_register.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
class BACKEND_EXPORT LayerNormGradExt : public pyboost::OpRunner {
 public:
  LayerNormGradExt(PrimitivePtr primitive, const DeviceContext *device_context)
      : OpRunner(std::move(primitive), device_context) {}
  ~LayerNormGradExt() override = default;

  virtual std::tuple<tensor::BaseTensorPtr,tensor::BaseTensorPtr,tensor::BaseTensorPtr> Call(const BaseTensorPtr &dy_tensor, const BaseTensorPtr &x_tensor, const ValueTuplePtr &normalized_shape, const BaseTensorPtr &mean_tensor, const BaseTensorPtr &variance_tensor, const BaseTensorPtr &gamma_tensor, const BaseTensorPtr &beta_tensor) = 0;

 protected:
  static const std::string &op_name() {return op_name_;}

  inline static std::string op_name_ = "LayerNormGradExt";
};

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PIPELINE_PYNATIVE_FORWARD_PYBOOST_OP_LAYERNORMGRADEXT_H_
