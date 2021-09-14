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
#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_ALL_TO_ALL_DYNAMIC_KERNEL_H
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_ALL_TO_ALL_DYNAMIC_KERNEL_H

#include <condition_variable>
#include <string>
#include "hccl/hccl_types.h"
#include "runtime/device/executor/dynamic_kernel.h"

namespace mindspore {
namespace device {
namespace ascend {
class AllToAllDynamicKernel : public DynamicKernel {
 public:
  AllToAllDynamicKernel(void *input_ptr, void *output_ptr, HcclDataType data_type, const string &group,
                        uint32_t rank_size, void *stream, const CNodePtr &cnode_ptr)
      : DynamicKernel(stream, cnode_ptr),
        input_ptr_(input_ptr),
        output_ptr_(output_ptr),
        data_type_(data_type),
        group_(group),
        rank_size_(rank_size) {}
  ~AllToAllDynamicKernel() override = default;
  void UpdateArgs() override;
  void Execute() override;
  void PostExecute() override;

 private:
  void CalcOpParam();
  void *input_ptr_{nullptr};
  void *output_ptr_{nullptr};
  HcclDataType data_type_;
  string group_;
  uint32_t rank_size_;
  void *send_counts_{nullptr};
  void *sdispls_{nullptr};
  void *recv_counts_{nullptr};
  void *rdispls_{nullptr};
  std::mutex hccl_mutex_;
  std::condition_variable cond_;
};
}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_ASCEND_EXECUTOR_ALL_TO_ALL_DYNAMIC_KERNEL_H
