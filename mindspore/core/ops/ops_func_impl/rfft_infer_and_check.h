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
#ifndef MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_RFFT_INFER_AND_CHECK_H_
#define MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_RFFT_INFER_AND_CHECK_H_

#include <vector>
#include <memory>
#include "ir/primitive.h"

namespace mindspore {
namespace ops {
// infer and check for  rfft
BaseShapePtr RFFTInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
TypePtr RFFTInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
int32_t RFFTCheckValidation(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
BaseShapePtr RFFTNInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
int32_t RFFTNCheckValidation(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);

// infer and check for irfft
BaseShapePtr IRFFTInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
TypePtr IRFFTInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
BaseShapePtr IRFFTNInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args);
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_RFFT_INFER_AND_CHECK_H_
