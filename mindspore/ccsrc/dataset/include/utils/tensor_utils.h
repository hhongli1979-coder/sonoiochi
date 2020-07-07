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
#ifndef EXAMPLES_INCLUDE_TENSOR_UTILS_H_
#define EXAMPLES_INCLUDE_TENSOR_UTILS_H_

#include <memory>
#include "dataset/core/constants.h"
#include "tensor.h"

namespace mindspore {
namespace dataset {

// Forward declare
class Tensor;

const std::shared_ptr<Tensor> GetImageTensor(std::string filename);

const std::shared_ptr<Tensor> GetRawTensor(std::string filename);

void SaveImageTensor(const std::shared_ptr<Tensor> &tensor, std::string filename);

void SaveRawTensor(const std::shared_ptr<Tensor> &tensor, std::string filename);

// compare the raw data in two tensors.
// If one wants to compare if two tensors are exact the same (i.e. have same shape, type), then use operator ==.
bool CompareTensor(const std::shared_ptr<Tensor> &tensor1, const std::shared_ptr<Tensor> &tensor2);

void GetItemAt(const std::shared_ptr<Tensor> &tensor, int64_t *o, const std::vector<dsize_t> &index);

}  // namespace dataset
}  // namespace mindspore

#endif  // EXAMPLES_INCLUDE_TENSOR_UTILS_H_