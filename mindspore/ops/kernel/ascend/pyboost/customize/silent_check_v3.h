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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SILENT_CHECK_V3_H_
#define MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SILENT_CHECK_V3_H_

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "debug/data_dump/device_statistic/common.h"
#include "include/backend/debug/data_dump/dump_json_parser.h"
#include "include/common/debug/common.h"
#include "ir/dtype/tensor_type.h"
#include "ir/named.h"
#include "kernel/kernel.h"
#include "op_def/auto_generate/gen_ops_primitive.h"
#include "runtime/device/device_address_utils.h"
#include "runtime/graph_scheduler/actor/actor_common.h"
#include "runtime/graph_scheduler/device_tensor_store.h"
#include "runtime/hardware/device_context.h"
#include "utils/log_adapter.h"
#include "include/backend/device_address.h"

namespace mindspore {
namespace silentcheck {
using device::DeviceAddressPtr;
using kernel::KernelTensor;
using kernel::KernelTensorPtr;
using mindspore::device::DeviceContext;
using TensorPtr = tensor::TensorPtr;
const char kAttrNeedSilentCheck[] = "need_silent_check";

class CheckState {
 public:
  CheckState() = default;
  ~CheckState() = default;

 public:
  KernelTensorPtr val = nullptr;
  KernelTensorPtr sfda = nullptr;
  KernelTensorPtr step = nullptr;
  KernelTensorPtr result = nullptr;

  DeviceAddressPtr worspace_addr = nullptr;
};
using CheckStatePtr = std::shared_ptr<CheckState>;

class SilentChecker {
 public:
  static SilentChecker &GetInstance();
  ~SilentChecker();
  void RegisterCheck(const kernel::KernelModPtr &kernel_mod);
  void InitializeCheck(const kernel::KernelModPtr &kernel_mod, const kernel::KernelTensor *dout);
  void ExecuteCheck(const kernel::KernelMod *kernel_mod, const kernel::KernelTensor *dout, void *stream_ptr);
  void UpdateDeviceContext(const DeviceContext *device_context) { device_context_ = device_context; }

 private:
  SilentChecker(const DeviceContext *device_context);

  void LaunchNormAsync(const KernelTensor *dout, const CheckStatePtr &state, void *stream_ptr);
  void LaunchSilentCheckAsync(const KernelTensor *dout, const CheckStatePtr &state, void *stream_ptr);

  KernelTensorPtr GenerateKernelTensor(TypeId dtype_id, const ShapeVector &shape, const ValuePtr &value = nullptr);

  std::unordered_map<const kernel::KernelMod *, CheckStatePtr> check_states_;
  const DeviceContext *device_context_ = nullptr;

  // kernel modules for checking
  kernel::KernelModPtr kernel_norm_ = nullptr;
  kernel::KernelModPtr kernel_silent_check_ = nullptr;

  // constants used by aclnnNorm
  KernelTensorPtr p_scalar_ = nullptr;
  KernelTensorPtr dim_ = nullptr;
  KernelTensorPtr keep_dim_ = nullptr;

  // constants used by aclnnSilentCheck
  KernelTensorPtr c_min_steps_ = nullptr;
  KernelTensorPtr c_thresh_l1_ = nullptr;
  KernelTensorPtr c_coeff_l1_ = nullptr;
  KernelTensorPtr c_thresh_l2_ = nullptr;
  KernelTensorPtr c_coeff_l2_ = nullptr;
  KernelTensorPtr npu_asd_detect_ = nullptr;
};
}  // namespace silentcheck
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_KERNEL_PYBOOST_CUSTOMIZE_SILENT_CHECK_V3_H_
