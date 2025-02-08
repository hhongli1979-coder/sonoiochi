/**
 * Copyright 2022-2024 Huawei Technologies Co., Ltd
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

#include "include/common/factory/func_factory.h"
#include "utils/log_adapter.h"

namespace mindspore::common {
void FunctionFactory::RegisterEvalFunc(const std::string &name, EvalFunctionPtr func) {
  if (Instance().eval_func_maps_.find(name) != Instance().eval_func_maps_.end()) {
    MS_LOG(WARNING) << "Eval func has been registered, type name: " << name;
  }
  Instance().eval_func_maps_[name] = func;
}

void FunctionFactory::RegisterConvTensorFunc(const std::string &name, ConvTensorFunctionPtr func) {
  if (Instance().conv_tensor_func_maps_.find(name) != Instance().conv_tensor_func_maps_.end()) {
    MS_LOG(WARNING) << "Conv tensor func has been registered, type name: " << name;
  }
  Instance().conv_tensor_func_maps_[name] = func;
}

EvalFunctionPtr FunctionFactory::GetEvalFunction(const std::string &name) {
  auto it = Instance().eval_func_maps_.find(name);
  if (it == Instance().eval_func_maps_.end()) {
    MS_LOG(WARNING) << "Get eval func ptr failed. func name: " << name;
    return nullptr;
  } else {
    return it->second;
  }
}

ConvTensorFunctionPtr FunctionFactory::GetConvTensorFunction(const std::string &name) {
  auto it = Instance().conv_tensor_func_maps_.find(name);
  if (it == Instance().conv_tensor_func_maps_.end()) {
    MS_LOG(WARNING) << "Get conv tensor func ptr failed. func name: " << name;
    return nullptr;
  } else {
    return it->second;
  }
}

FunctionFactory &FunctionFactory::Instance() {
  static FunctionFactory factoryInstance;
  return factoryInstance;
}

}  // namespace mindspore::common
