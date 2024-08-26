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
#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_BOOST_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_BOOST_H_
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "include/backend/visible.h"
#include "mindspore/ccsrc/backend/operator/boost_base_model.h"
namespace mindspore {
namespace kernel {

class BACKEND_EXPORT BoostModel : public BoostBaseModel {
 public:
  BoostModel() {}
  ~BoostModel() = default;
  void init_data(const llama_data &data) override;
  void init() override;
  int set_weight(const std::map<std::string, mindspore::tensor::TensorPtr> &map) override;
  std::vector<mindspore::tensor::TensorPtr> forward(const std::vector<mindspore::tensor::TensorPtr> &vec) override;
  int add_flags(bool is_first, bool training) override;

 private:
  std::shared_ptr<void> llama_;
};
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_BOOST_H_
