/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_OP_FUNC_IMPL_UNIFORM_INT_H
#define MINDSPORE_CORE_OPS_OP_FUNC_IMPL_UNIFORM_INT_H

#include <set>
#include <memory>
#include <vector>
#include "mindapi/base/macros.h"
#include "ops/ops_func_impl/op_func_impl.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
class MIND_API UniformIntRealFuncImpl : public OpFuncImpl {
 public:
  UniformIntRealFuncImpl() = default;
  virtual ~UniformIntRealFuncImpl() = default;

  BaseShapePtr InferShape(const PrimitivePtr &, const std::vector<AbstractBasePtr> &input_args) const override;
};

class MIND_API UniformIntFuncImpl : public UniformIntRealFuncImpl {
 public:
  UniformIntFuncImpl() = default;
  ~UniformIntFuncImpl() = default;

  TypePtr InferType(const PrimitivePtr &, const std::vector<AbstractBasePtr> &) const override {
    return std::make_shared<TensorType>(kInt32);
  }

  int32_t CheckValidation(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;
  std::set<int64_t> GetValueDependArgIndices() const override { return {0}; }
};

using UniformIntFuncImplPtr = std::shared_ptr<UniformIntFuncImpl>;
}  // namespace mindspore::ops
#endif  // MINDSPORE_CORE_OPS_OP_FUNC_IMPL_UNIFORM_INT_H
