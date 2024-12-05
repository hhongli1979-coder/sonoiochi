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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_DEVICE_CONTEXT_CONF_OP_PRECISION_CONF_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_DEVICE_CONTEXT_CONF_OP_PRECISION_CONF_H_

#include "runtime/hardware/device_context_manager.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace gpu {
class OpPrecisionConf {
 public:
  OpPrecisionConf() = default;
  ~OpPrecisionConf() = default;
  OpPrecisionConf(const OprecisionConf &) = delete;
  OpPrecisionConf &operator=(const OprecisionConf &) = delete;
  static std::shared_ptr<OprecisionConf> GetInstance();
  void set_matmul_allow_tf32(const std::string &value) {matmul_allow_tf32_ = value; }
  std::string matmul_allow_tf32();
  void set_conv_allow_tf32()(const std::string &value) {conv_allow_tf32_ = value; }
  std::string conv_allow_tf32();

 private:
  static std::shared_ptr<OpPrecisionConf> inst_context_;
  std::string matmul_allow_tf32_{""};
  std::string conv_allow_tf32_{""};
};

void RegOpPrecisionConf(py::module *m);
}  // namespace gpu
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_GPU_DEVICE_CONTEXT_CONF_OP_PRECISION_CONF_H_
