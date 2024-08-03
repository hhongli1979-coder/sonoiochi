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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_TRANSFOMER_BOOST_ATB_LLAMA_BOOST_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_TRANSFOMER_BOOST_ATB_LLAMA_BOOST_H_
#include <vector>
#include "include/backend/visible.h"
#include "mindspore/ccsrc/backend/operator/boost_base_model.h"

#include "atb_speed/base/model.h"
#include "atb_speed/utils/model_factory.h"
#include "atb_speed/utils/singleton.h"

namespace mindspore {
namespace kernel {
class BACKEND_EXPORT LlamaBoostModelATB : public BoostBaseModel {
 public:
  LlamaBoostModelATB();
  ~LlamaBoostModelATB() = default;
  void init(const std::vector<tensor::TensorPtr> &weight) override;
  void forward(const std::vector<tensor::TensorPtr> &input, const std::vector<tensor::TensorPtr> &output) override;

  // void *GetWorkSpace(const uint64_t bufferSize);

  // atb::Tensor CreateInternalTensorFromDesc(const atb::TensorDesc &tensorDesc);

 private:
  const std::string &GetParam() { return param_; }

 private:
  std::string param_{""};
  std::shared_ptr<atb_speed::Model> atb_model_{nullptr};
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_TRANSFOMER_BOOST_ATB_LLAMA_BOOST_H_
