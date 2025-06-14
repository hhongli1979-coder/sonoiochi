/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_FUNC_REGISTER_H_
#define MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_FUNC_REGISTER_H_

#include "include/common/visible.h"
#include "utils/log_adapter.h"
#include <pybind11/pybind11.h>
#include <map>
#include <string>
#include <mutex>
namespace ms::graph {

class FRONTEND_EXPORT FunctionRegistry {
 public:
  static FunctionRegistry &GetInstance();

  FunctionRegistry(const FunctionRegistry &) = delete;
  FunctionRegistry &operator=(const FunctionRegistry &) = delete;

  template <typename Func>
  void registerFunction(const std::string &name, Func func) {
    std::lock_guard<std::mutex> lock(mutex_);
    MS_LOG(ERROR) << "Register function for " << name;
    registry_[name] = reinterpret_cast<void *>(static_cast<typename std::decay<Func>::type>(func));
  }

  template <typename T>
  T getFunction(const std::string &name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = registry_.find(name);
    if (it != registry_.end()) {
      MS_LOG(ERROR) << "Find register func for " << name;
      return reinterpret_cast<T>(it->second);
    } else {
      MS_LOG(EXCEPTION) << "Can not find register func, op name: " << name;
    }
  }

 private:
  FunctionRegistry() {}
  std::map<std::string, void *> registry_;
  std::mutex mutex_;
};

template <typename T>
T get_function_ptr(const std::string &name) {
  return FunctionRegistry::GetInstance().getFunction<T>(name);
}

// 定义一个辅助类用于注册函数
template <typename Func>
class RegisterFunction {
 public:
  RegisterFunction(const std::string &name, Func func) { FunctionRegistry::GetInstance().registerFunction(name, func); }
};

// 定义一个宏，用于注册函数
#define MS_PY_MODULE(name, func) \
  static ms::graph::RegisterFunction<decltype(func)> __attribute__((unused)) __##func##_registrar(#name, func)

}  // namespace ms::graph
#endif  // MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_FUNC_REGISTER_H_
