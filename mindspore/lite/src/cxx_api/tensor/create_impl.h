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

#ifndef MINDSPORE_LITE_SRC_CXX_API_TENSOR_CREATE_IMPL_H
#define MINDSPORE_LITE_SRC_CXX_API_TENSOR_CREATE_IMPL_H

#include <string>
#include <vector>
#include <memory>
#include "src/cxx_api/tensor/tensor_impl.h"

namespace mindspore {
std::shared_ptr<MSTensor::Impl> CreateImpl(const std::string &name, enum DataType type,
                                           const std::vector<int64_t> &shape, const void *data, size_t data_len);
std::shared_ptr<MSTensor::Impl> StringsToImpl(const std::string &name, const std::vector<std::string> &str);
std::vector<std::string> ImplToStrings(const std::shared_ptr<MSTensor::Impl> &impl);
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_CXX_API_TENSOR_CREATE_IMPL_H
