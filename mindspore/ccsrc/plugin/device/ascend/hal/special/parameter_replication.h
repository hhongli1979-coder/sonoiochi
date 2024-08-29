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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_SPECIAL_PARAMETER_REPLICATION_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_SPECIAL_PARAMETER_REPLICATION_H_

#include "plugin/device/ascend/hal/hardware/ge_device_res_manager.h"

namespace mindspore {
namespace device {
namespace ascend {
class ParamReplication {
 public:
  explicit ParamReplication(const GeDeviceResManager *res_mgr) : res_mgr_(res_mgr) {}
  ~ParamReplication() = default;

  int SendRecv(const std::vector<tensor::TensorPtr> &params, int src_rank, int dst_rank);

 private:
  int CopyParamsInBatches(const std::vector<tensor::TensorPtr> &params, int src_rank, int dst_rank,
                          size_t xchg_info_size);
  int CopyParamsOneByOne(const std::vector<tensor::TensorPtr> &params, int src_rank, int dst_rank);

 private:
  const GeDeviceResManager *res_mgr_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_HAL_SPECIAL_PARAMETER_REPLICATION_H_
