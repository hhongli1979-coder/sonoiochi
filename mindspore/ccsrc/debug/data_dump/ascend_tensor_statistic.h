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

#ifndef MINDSPORE_CCSRC_DEBUG_TENSOR_STATISTIC_H_
#define MINDSPORE_CCSRC_DEBUG_TENSOR_STATISTIC_H_

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "runtime/graph_scheduler/actor/actor_common.h"
#include "runtime/graph_scheduler/device_tensor_store.h"
#include "runtime/hardware/device_context.h"
#include "ir/dtype/tensor_type.h"
#include "runtime/device/device_address_utils.h"
#include "include/common/debug/common.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "mindrt/include/async/async.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace ascend_tensor_stat {
class TensorStat {
 public:
  TensorStat(const string &type, const string &name, size_t task_id, size_t stream_id, uint64_t timestamp,
             const string &io, size_t slot, size_t data_size, const string &data_type, const string &shape,
             const string &max_value, const string &min_value, const string &avg_value, size_t count)
      : type_(type),
        name_(name),
        task_id_(task_id),
        stream_id_(stream_id),
        timestamp_(timestamp),
        io_(io),
        slot_(slot),
        data_size_(data_size),
        data_type_(data_type),
        shape_(shape),
        max_value_(max_value),
        min_value_(min_value),
        avg_value_(avg_value),
        count_(count) {}
  TensorStat() = default;

 public:
  string type_;
  string name_;
  size_t task_id_;
  size_t stream_id_;
  uint64_t timestamp_;
  string io_;
  size_t slot_;
  size_t data_size_;
  string data_type_;
  string shape_;
  string max_value_;
  string min_value_;
  string avg_value_;
  size_t count_;
};
}  // namespace ascend_tensor_stat

namespace runtime {
using device::DeviceAddressPtr;
using kernel::KernelTensor;
using kernel::KernelTensorPtr;
using mindspore::device::DeviceContext;
using mindspore::kernel::KernelLaunchAddr;

class StatisticKernel {
 public:
  StatisticKernel(const DeviceContext *device_context, string kernel_name)
      : device_context_(device_context), kernel_name_(kernel_name) {
    MS_LOG(WARNING) << "ENTER StatisticKernel CONSTRUCT";
    kernel_mod_ = device_context_->GetKernelExecutor(false)->CreateKernelMod(kernel_name);
    MS_EXCEPTION_IF_NULL(kernel_mod_);
    supported_dtype_ = {kNumberTypeBFloat16, kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64,
                        kNumberTypeFloat,    kNumberTypeDouble,  kNumberTypeInt,     kNumberTypeInt8,
                        kNumberTypeUInt8,    kNumberTypeInt16,   kNumberTypeInt32,   kNumberTypeInt64,
                        kNumberTypeBool};
  }
  DeviceAddressPtr GenerateDeviceAddress(const uint32_t &stream_id, const size_t &mem_size, const TypeId &dtype_id,
                                         const ShapeVector &shape, const ValuePtr &value = nullptr);
  DeviceAddressPtr GetWorkSpaceDeviceAddress(const uint32_t stream_id, const vector<KernelTensor *> &inputs,
                                             const vector<KernelTensor *> &outputs);
  DeviceAddressPtr GetOutputDeviceAddress(const uint32_t stream_id, TypeId dtype_id);
  TensorPtr SyncExecKernel(const uint32_t stream_id, KernelTensor *input, const DeviceContext *device_context);
  void PrintTensorInfo(KernelTensor *kernel_tensor, const string &info);
  TensorPtr SyncDeviceToHostTensor(DeviceAddressPtr device_addr);
  bool isSupportedDType(const KernelTensor *tensor) {
    MS_EXCEPTION_IF_NULL(tensor);
    return supported_dtype_.find(tensor->dtype_id()) != supported_dtype_.end();
  }

 protected:
  const DeviceContext *device_context_{nullptr};
  string kernel_name_;
  kernel::KernelModPtr kernel_mod_;
  std::set<TypeId> supported_dtype_;
};

class MeanStatisticKernel : StatisticKernel {
 public:
  explicit MeanStatisticKernel(const DeviceContext *device_context)
      : StatisticKernel(device_context, ops::kNameMeanExt) {
    std::set<TypeId> vaild_id = {kNumberTypeBFloat16, kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64,
                                 kNumberTypeFloat,    kNumberTypeDouble,  kNumberTypeInt,     kNumberTypeInt8,
                                 kNumberTypeUInt8,    kNumberTypeInt16,   kNumberTypeInt32,   kNumberTypeInt64};
    supported_dtype_ = vaild_id;
  }
  TensorPtr SyncExecKernel(const uint32_t stream_id, KernelTensor *input, const DeviceContext *device_context);
  DeviceAddressPtr GetAxisDeviceAddress(const uint32_t stream_id, size_t dim);
  DeviceAddressPtr GetKeepDimsDeviceAddress(const uint32_t stream_id);
  DeviceAddressPtr GetDtypeDeviceAddress(const uint32_t stream_id, const TypeId &);
  bool isSupportedDType(const KernelTensor *tensor) {
    MS_EXCEPTION_IF_NULL(tensor);
    return supported_dtype_.find(tensor->dtype_id()) != supported_dtype_.end();
  }

 protected:
  std::set<TypeId> supported_dtype_;
};

}  // namespace runtime
ascend_tensor_stat::TensorStat GetKernelTensorStats(const DeviceContext *device_context, runtime::KernelTensor *tensor,
                                                    bool is_input, size_t, const string &, const string &);
void DumpKernelTensorStats(const DeviceContext *device_context, vector<runtime::KernelTensor *> tensors, bool is_input,
                           const string &, const string &);
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_DEBUG_TENSOR_STATISTIC_H_
