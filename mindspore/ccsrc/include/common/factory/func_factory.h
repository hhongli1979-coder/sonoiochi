/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_FUNC_FACTORY_H
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_FUNC_FACTORY_H

#include <functional>
#include <unordered_map>
#include <string>

#include "pybind11/pybind11.h"
#include "include/common/visible.h"

namespace py = pybind11;
using EvalFunctionPtr = py::object (*)(const py::list &args);
namespace mindspore::common {
class COMMON_EXPORT EvalFunctionFactory {
 public:
  static void Register(const std::string &name, EvalFunctionPtr func);
  static EvalFunctionPtr GetEvalFunction(const std::string &name);

  class RegisterHelper {
   public:
    RegisterHelper(const std::string &name, EvalFunctionPtr func) {
      mindspore::common::EvalFunctionFactory::Register(name, func);
    }
  };

 private:
  EvalFunctionFactory() = default;
  ~EvalFunctionFactory() = default;
  static EvalFunctionFactory &Instance();

  std::unordered_map<std::string, EvalFunctionPtr> func_maps_;
};

#define REGISTER_EVAL_FUNCTION(name, func) \
  static mindspore::common::EvalFunctionFactory::RegisterHelper g_register_##func(#name, func);

}  // namespace mindspore::common
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_FUNC_FACTORY_H
