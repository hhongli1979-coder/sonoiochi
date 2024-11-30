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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_DEVICE_CONTEXT_CONF_OP_PRECISION_CONF_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_DEVICE_CONTEXT_CONF_OP_PRECISION_CONF_H_

#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
class OpPrecisionConf {
 public:
  static OpPrecisionConf &GetInstance() {
    static OpPrecisionConf instance;
    return instance;
  }

  void SetPrecisionMode(const std::string &value)

 private:
  OpPrecisionConf() = default;
  ~OpPrecisionConf() = default;
  DISABLE_COPY_AND_ASSIGN(OpPrecisionConf);
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_DEVICE_CONTEXT_CONF_OP_PRECISION_CONF_H_
