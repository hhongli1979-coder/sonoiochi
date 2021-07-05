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

#include "src/cxx_api/tensor/create_impl_interface.h"
#include <memory>
#include <string>
#include <vector>
#include "src/cxx_api/tensor/tensor_impl.h"

namespace mindspore {
namespace {
static CreateTensorImplFunc CreateImplFunc = nullptr;

static StringsToTensorImplFunc StringsToImplFunc = nullptr;

static TensorImplToStringsFunc ImplToStringsFunc = nullptr;
}  // namespace

void CreateImplFuncInit(const CreateTensorImplFunc &create_impl_func,
                        const StringsToTensorImplFunc &strings_to_impl_func,
                        const TensorImplToStringsFunc &impl_to_strings_func) {
  CreateImplFunc = create_impl_func;
  StringsToImplFunc = strings_to_impl_func;
  ImplToStringsFunc = impl_to_strings_func;
}

std::shared_ptr<MSTensor::Impl> CreateMSTensorImpl(const std::string &name, enum DataType type,
                                                   const std::vector<int64_t> &shape, const void *data,
                                                   size_t data_len) {
  if (CreateImplFunc == nullptr) {
    MS_LOG(ERROR) << "create impl func is nullptr";
    return nullptr;
  }
  return CreateImplFunc(name, type, shape, data, data_len);
}

std::shared_ptr<MSTensor::Impl> StringsToMSTensorImpl(const std::string &name, const std::vector<std::string> &str) {
  if (StringsToImplFunc == nullptr) {
    MS_LOG(ERROR) << "create impl for string's func  is nullptr";
    return nullptr;
  }
  return StringsToImplFunc(name, str);
}

std::vector<std::string> MSTensorImplToStrings(const std::shared_ptr<MSTensor::Impl> &impl) {
  if (ImplToStringsFunc == nullptr) {
    MS_LOG(ERROR) << "convert impl to string's func  is nullptr";
    return {};
  }
  return ImplToStringsFunc(impl);
}
}  // namespace mindspore
