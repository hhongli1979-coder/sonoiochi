/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_OP_CREATE_H_
#define MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_OP_CREATE_H_

#include "utils/hash_map.h"
#include "kernel/pyboost/op_base.h"
#include "include/backend/visible.h"

namespace mindspore {
namespace kernel {
namespace pyboost {

using OpCreaterTpl = std::function<std::shared_ptr<void>(void)>;

template <typename T>
using OpCreater = std::function<std::shared_ptr<T>(void)>;

class BACKEND_EXPORT OpFactory {
 public:
  static OpFactory &Get() {
    static OpFactory instance;
    return instance;
  }

  template <class T>
  void Register(const std::string &name, const std::string &device, std::string &&op_type, OpCreater<T> &&func) {
    MS_LOG(DEBUG) << "Reg for op " << name << " on device " << device;
    auto ret = op_creater_.try_emplace(std::move(op_type), std::move(func));
    if (!ret.second) {
      MS_LOG(WARNING) << "Duplicate op creater for " << name << " on device " << device;
    }
  }

  template <typename T>
  std::shared_ptr<T> Create(const string &name, const string &device) {
    const auto iter = op_creater_.find(device + name);
    if (iter == op_creater_.end()) {
      MS_LOG(EXCEPTION) << "Not found op " << name << " on device " << device;
    }
    return std::static_pointer_cast<T>(iter->second());
  }

  template <typename T>
  bool IsRegistered(const string &name, const std::string &device) const {
    return op_creater_.find(device + name) != op_creater_.end();
  }

 private:
  OpFactory() = default;
  ~OpFactory() = default;
  DISABLE_COPY_AND_ASSIGN(OpFactory);

  mindspore::HashMap<std::string, OpCreaterTpl> op_creater_;
};

#define TO_STRING(x) #x

#define CREATE_PYBOOST_OP(NAME, DEVICE) \
  mindspore::kernel::pyboost::OpFactory::Get().Create<mindspore::kernel::pyboost::NAME>(#NAME, DEVICE);

#define IS_PYBOOST_OP_REGISTERED(NAME, DEVICE) \
  mindspore::kernel::pyboost::OpFactory::Get().IsRegistered<mindspore::kernel::pyboost::NAME>(#NAME, DEVICE));

}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_OP_CREATE_H_
   //
