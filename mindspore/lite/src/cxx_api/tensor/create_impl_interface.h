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

#ifndef MINDSPORE_LITE_SRC_CXX_API_TENSOR_CREATE_IMPL_INTERFACE_H
#define MINDSPORE_LITE_SRC_CXX_API_TENSOR_CREATE_IMPL_INTERFACE_H

#include <memory>
#include <string>
#include <vector>
#include "src/cxx_api/tensor/tensor_impl.h"

namespace mindspore {
using CreateTensorImplFunc = std::function<std::shared_ptr<MSTensor::Impl>(
  const std::string &, enum DataType, const std::vector<int64_t> &, const void *, size_t)>;

using StringsToTensorImplFunc =
  std::function<std::shared_ptr<MSTensor::Impl>(const std::string &, const std::vector<std::string> &)>;

using TensorImplToStringsFunc = std::function<std::vector<std::string>(const std::shared_ptr<MSTensor::Impl> &)>;

void MS_API CreateImplFuncInit(const CreateTensorImplFunc &, const StringsToTensorImplFunc &,
                               const TensorImplToStringsFunc &);

std::shared_ptr<MSTensor::Impl> MS_API CreateMSTensorImpl(const std::string &name, enum DataType type,
                                                          const std::vector<int64_t> &shape, const void *data,
                                                          size_t data_len);

std::shared_ptr<MSTensor::Impl> MS_API StringsToMSTensorImpl(const std::string &name,
                                                             const std::vector<std::string> &str);

std::vector<std::string> MS_API MSTensorImplToStrings(const std::shared_ptr<MSTensor::Impl> &impl);
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_CXX_API_TENSOR_CREATE_IMPL_INTERFACE_H
