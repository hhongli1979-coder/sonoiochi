/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_FUNCTIONS_H_
#define MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_FUNCTIONS_H_

#include <optional>
#include "ir/base_tensor.h"
#include "include/backend/visible.h"

namespace mindspore {
namespace kernel {
namespace pyboost_test {
tensor::BaseTensorPtr BACKEND_EXPORT transpose(const tensor::BaseTensorPtr &input, const ValueTuplePtr &input_perm);
tensor::BaseTensorPtr BACKEND_EXPORT addmm(const tensor::BaseTensorPtr &input, const tensor::BaseTensorPtr &mat1,
                                           const tensor::BaseTensorPtr &mat2, const ScalarPtr &beta,
                                           const ScalarPtr &alpha);
tensor::BaseTensorPtr BACKEND_EXPORT reshape(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape);
tensor::BaseTensorPtr BACKEND_EXPORT view(const tensor::BaseTensorPtr &input_tensor, const ValueTuplePtr &shape);
tensor::BaseTensorPtr BACKEND_EXPORT matmul_ext(const tensor::BaseTensorPtr &input_tensor,
                                                const tensor::BaseTensorPtr &mat2_tensor);
tensor::BaseTensorPtr BACKEND_EXPORT add(const tensor::BaseTensorPtr &input_tensor,
                                         const tensor::BaseTensorPtr &other_tensor);
tensor::BaseTensorPtr BACKEND_EXPORT contiguous(const tensor::BaseTensorPtr &input_tensor);
tensor::BaseTensorPtr BACKEND_EXPORT dense(const tensor::BaseTensorPtr &input_tensor,
                                           const tensor::BaseTensorPtr &weight_tensor,
                                           const std::optional<tensor::BaseTensorPtr> &bias_tensor);
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_OPS_KERNEL_FUNCTIONS_FUNCTIONS_H_
