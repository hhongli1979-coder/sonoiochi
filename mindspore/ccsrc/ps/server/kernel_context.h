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

#ifndef MINDSPORE_CCSRC_PS_SERVER_KERNEL_CONTEXT_H_
#define MINDSPORE_CCSRC_PS_SERVER_KERNEL_CONTEXT_H_

#include <any>
#include <string>
#include <unordered_map>
#include "ps/common/common.h"

namespace mindspore {
namespace ps {
class KernelContext {
 public:
  static KernelContext &GetInstance() {
    static KernelContext instance;
    return instance;
  }
  template <typename T>
  void put_value(const std::string &name, T value) {
    ctx_[name] = value;
  }

  template <typename T>
  T value(const std::string &name) {
    try {
      T value = std::any_cast<T>(ctx_[name]);
      return value;
    } catch (const std::exception &e) {
      MS_LOG(EXCEPTION) << "Context value of " << name << " is not set.";
    }
  }

  template <typename T>
  T &mutable_value(const std::string &name) {
    try {
      return std::any_cast<T &>(ctx_[name]);
    } catch (const std::exception &e) {
      MS_LOG(EXCEPTION) << "Context value of " << name << " is not set.";
    }
  }

  void remove_value(const std::string &name);
  bool has_value(const std::string &name);
  void set_curr_iter_num(size_t num);
  size_t curr_iter_num();

 private:
  KernelContext() = default;
  ~KernelContext() = default;
  KernelContext(const KernelContext &) = delete;
  KernelContext &operator=(const KernelContext &) = delete;

  std::unordered_map<std::string, std::any> ctx_;
  size_t curr_iter_num_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_KERNEL_CONTEXT_H_
