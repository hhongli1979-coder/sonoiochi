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
#include "ir/value.h"

namespace py = pybind11;
using EvalFunctionPtr = py::object (*)(const py::list &args);
using ConvTensorFunctionPtr = std::vector<mindspore::ValuePtr> (*)(const py::list &args);
namespace mindspore::common {
class COMMON_EXPORT FunctionFactory {
 public:
  static void RegisterEvalFunc(const std::string &name, EvalFunctionPtr func);
  static void RegisterConvTensorFunc(const std::string &name, ConvTensorFunctionPtr func);
  static EvalFunctionPtr GetEvalFunction(const std::string &name);
  static ConvTensorFunctionPtr GetConvTensorFunction(const std::string &name);

  class RegisterHelper {
   public:
    explicit RegisterHelper(const std::string &name, EvalFunctionPtr func) {
      mindspore::common::FunctionFactory::RegisterEvalFunc(name, func);
    }
    explicit RegisterHelper(const std::string &name, ConvTensorFunctionPtr func) {
      mindspore::common::FunctionFactory::RegisterConvTensorFunc(name, func);
    }
  };

 private:
  FunctionFactory() = default;
  ~FunctionFactory() = default;
  static FunctionFactory &Instance();

  std::unordered_map<std::string, EvalFunctionPtr> eval_func_maps_;
  std::unordered_map<std::string, ConvTensorFunctionPtr> conv_tensor_func_maps_;
};

#define REGISTER_EVAL_FUNCTION(name, func) \
  static mindspore::common::FunctionFactory::RegisterHelper g_register_##func(#name, func);

#define REGISTER_CONV_TENSOR_FUNCTION(name, func) \
  static mindspore::common::FunctionFactory::RegisterHelper g_register_##func(#name, func);

}  // namespace mindspore::common
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_OP_FUNCTION_FUNC_FACTORY_H
