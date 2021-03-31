/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_OPTIMIZER_KERNEL_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_OPTIMIZER_KERNEL_H_

#include <memory>
#include <string>
#include <vector>
#include "backend/kernel_compiler/common_utils.h"
#include "backend/kernel_compiler/cpu/cpu_kernel.h"
#include "ps/common/common.h"
#include "ps/server/addr_storage.h"
#include "ps/server/kernel/param_name_type.h"

namespace mindspore {
namespace ps {
using kernel::IsSameShape;
using kernel::USE_NESTEROV;

class OptimizerKernel : public kernel::CPUKernel {
 public:
  OptimizerKernel() = default;
  virtual ~OptimizerKernel() = default;
  virtual void InitKernel(const CNodePtr &kernel_node) {}
  virtual bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
                      const std::vector<AddressPtr> &outputs) {
    return true;
  }
  virtual void AllocMem(const CNodePtr &kernel_node, std::shared_ptr<AddrStorage> addr_storage) = 0;

  void set_name_and_type(const ParamNameAndType &name_and_type) { name_and_type_ = name_and_type; }
  const std::vector<std::string> &input_names() { return name_and_type_.GetInputNames(); }
  const std::vector<std::string> &workspace_names() { return name_and_type_.GetWorkspaceNames(); }
  const std::vector<std::string> &output_names() { return name_and_type_.GetOutputNames(); }

 protected:
  template <typename T>
  void Print(void *addr, size_t size, std::string name = "", size_t limit = 64) {
    MS_LOG(INFO) << "Print content for " << name;
    T *buff = reinterpret_cast<T *>(addr);
    if (size > limit) {
      size = limit;
    }
    for (size_t i = 0; i < size / sizeof(T); i++) {
      std::cout << buff[i] << " ";
    }
    std::cout << std::endl;
    return;
  }
  ParamNameAndType name_and_type_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_OPTIMIZER_KERNEL_H_
