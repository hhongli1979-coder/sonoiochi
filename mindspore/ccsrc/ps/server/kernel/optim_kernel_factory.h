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

#ifndef MINDSPORE_CCSRC_PS_SERVER_OPTIM_KERNEL_FACTORY_H_
#define MINDSPORE_CCSRC_PS_SERVER_OPTIM_KERNEL_FACTORY_H_

#include <memory>
#include <string>
#include <vector>
#include <utility>
#include <unordered_map>
#include "ps/common/common.h"
#include "ps/server/kernel/optimizer_kernel.h"
#include "ps/server/kernel/param_name_type.h"

namespace mindspore {
namespace ps {
using OptimKernelCreator = std::function<std::shared_ptr<OptimizerKernel>()>;
class OptimKernelFactory {
 public:
  static OptimKernelFactory &GetInstance() {
    static OptimKernelFactory instance;
    return instance;
  }
  void Register(const std::string &name, const ParamNameAndType &name_and_type, OptimKernelCreator &&creator);
  std::shared_ptr<OptimizerKernel> Create(const std::string &name, const CNodePtr &kernel_node);

 private:
  OptimKernelFactory() = default;
  ~OptimKernelFactory() = default;
  OptimKernelFactory(const OptimKernelFactory &) = delete;
  OptimKernelFactory &operator=(const OptimKernelFactory &) = delete;
  bool Matched(const ParamNameAndType &name_and_type, const CNodePtr &kernel_node);

  std::unordered_map<std::string, std::vector<std::pair<ParamNameAndType, OptimKernelCreator>>> name_to_creator_map_;
};

class OptimKernelRegister {
 public:
  OptimKernelRegister(const std::string &name, const ParamNameAndType &name_and_type, OptimKernelCreator &&creator) {
    OptimKernelFactory::GetInstance().Register(name, name_and_type, std::move(creator));
  }
};

#define REG_OPTIM_KERNEL(NAME, NAME_AND_TYPE, CLASS, T)                                                 \
  static_assert(std::is_base_of<OptimizerKernel, CLASS<T>>::value, " must be base of OptimizerKernel"); \
  static const OptimKernelRegister g_##NAME##_##T##_optim_kernel_reg(#NAME, NAME_AND_TYPE,              \
                                                                     []() { return std::make_shared<CLASS<T>>(); });
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_OPTIM_KERNEL_FACTORY_H_
