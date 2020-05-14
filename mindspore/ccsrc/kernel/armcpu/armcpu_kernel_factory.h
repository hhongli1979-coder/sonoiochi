/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_KERNEL_ARMCPU_ARMCPU_KERNEL_FACTORY_H_
#define MINDSPORE_KERNEL_ARMCPU_ARMCPU_KERNEL_FACTORY_H_

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include "common/utils.h"
#include "kernel/armcpu/armcpu_kernel.h"

namespace mindspore {
namespace kernel {
using ARMCPUKernelCreator = std::function<std::shared_ptr<ARMCPUKernel>()>;
class ARMCPUKernelFactory {
 public:
  static ARMCPUKernelFactory &Get();
  void Register(const std::string &kernel_name, ARMCPUKernelCreator &&kernel_creator);
  std::shared_ptr<ARMCPUKernel> Create(const std::string &kernel_name);

 private:
  ARMCPUKernelFactory() = default;
  ~ARMCPUKernelFactory() = default;
  DISABLE_COPY_AND_ASSIGN(ARMCPUKernelFactory)
  std::map<std::string, ARMCPUKernelCreator> kernel_creators_;
};

class ARMCPUKernelRegistrar {
 public:
  ARMCPUKernelRegistrar(const std::string &kernel_name, ARMCPUKernelCreator &&kernel_creator) {
    ARMCPUKernelFactory::Get().Register(kernel_name, std::move(kernel_creator));
  }
  ~ARMCPUKernelRegistrar() = default;
};

#define MS_REG_ARMCPU_KERNEL(KERNEL_NAME, KERNEL_CLASS)                \
  static const ARMCPUKernelRegistrar g_cpu_kernel_##KERNEL_NAME##_reg( \
    #KERNEL_NAME, []() { return std::make_shared<KERNEL_CLASS>(); });

}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_KERNEL_ARMCPU_ARMCPU_KERNEL_FACTORY_H_
