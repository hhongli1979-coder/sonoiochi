/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LAUNCH_KERNEL_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LAUNCH_KERNEL_H_

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "backend/session/kernel_graph.h"

namespace mindspore::device {
const std::map<TypeId, size_t> type_map = {{kNumberTypeBool, 1},    {kNumberTypeInt, 4},     {kNumberTypeInt8, 1},
                                           {kNumberTypeInt16, 2},   {kNumberTypeInt32, 4},   {kNumberTypeInt64, 8},
                                           {kNumberTypeUInt, 4},    {kNumberTypeUInt8, 1},   {kNumberTypeUInt16, 2},
                                           {kNumberTypeUInt32, 4},  {kNumberTypeUInt64, 8},  {kNumberTypeFloat, 4},
                                           {kNumberTypeFloat16, 2}, {kNumberTypeFloat32, 4}, {kNumberTypeFloat64, 8}};

class LaunchKernel {
 public:
  LaunchKernel(TypeId dtype, void *stream)
      : dtype_(dtype), stream_(stream), input_addr_(nullptr), output_addr_(nullptr), temp(0) {}

  virtual ~LaunchKernel() = default;

  uint8_t *GetInputAddr() { return input_addr_; }

  void SetInputAddr(void *input_addr) { input_addr_ = static_cast<uint8_t *>(input_addr); }

  uint8_t *GetoutputAddr() { return output_addr_; }

  void SetOutputAddr(void *output_addr) { output_addr_ = static_cast<uint8_t *>(output_addr); }

  ValueNodePtr ConstructRunOpValueNode(const std::shared_ptr<session::KernelGraph> &graph,
                                       const tensor::TensorPtr &input_tensor);
  std::shared_ptr<session::KernelGraph> ConstructGraphBasedOnSingleOp(
    const std::string &op_name, const std::vector<TypeId> &input_dtypes, const std::vector<ShapeVector> &input_shapes,
    const std::vector<TypeId> &output_dtypes, const std::vector<std::vector<size_t>> &output_shapes);
  std::shared_ptr<session::KernelGraph> ConstructKernelGraph(std::string kernel_name, size_t total_size);

  virtual kernel::AddressPtr ObtainKernelInput() = 0;
  virtual kernel::AddressPtr ObtainKernelOutput(size_t output_size) = 0;

 protected:
  TypeId dtype_;
  void *stream_;
  uint8_t *input_addr_;
  uint8_t *output_addr_;
  float temp;
};
}  // namespace mindspore::device
#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_LAUNCH_KERNEL_H_
