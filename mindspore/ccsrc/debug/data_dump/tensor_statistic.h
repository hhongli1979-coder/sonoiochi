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
#include "runtime/hardware/device_context.h"
#include "utils/log_adapter.h"
#include "debug/debug_services.h"

namespace mindspore {

namespace datadump {
using device::DeviceAddressPtr;
using kernel::KernelTensor;
using kernel::KernelTensorPtr;
using mindspore::device::DeviceContext;
using TensorPtr = tensor::TensorPtr;

class DumpTensorInfo {
 public:
  DumpTensorInfo(const DeviceContext *dc, KernelTensor *t, bool in, size_t s, const string &name, const string &type)
      : device_context(dc), tensor(t), is_input(in), slot(s), op_name(name), op_type(type) {}
  const DeviceContext *device_context;
  KernelTensor *tensor;
  bool is_input;
  size_t slot;
  string op_name;
  string op_type;
};

DebugServices::TensorStat GetKernelTensorStats(const DumpTensorInfo &);
void DumpKernelTensorStats(const DeviceContext *device_context, vector<device::DeviceAddress *> tensors, bool is_input,
                           const CNodePtr &node, uint32_t graph_id);

}  // namespace datadump

}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_DEBUG_TENSOR_STATISTIC_H_
