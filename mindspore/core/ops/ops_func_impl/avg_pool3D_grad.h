/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_AVG_POOL_3D_GRAD_H_
#define MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_AVG_POOL_3D_GRAD_H_

#include "ops/ops_func_impl/op_func_impl.h"

namespace mindspore {
namespace ops {
constexpr auto kNameAvgPoolGrad = "AvgPoolGrad";
class MIND_API AvgPool3DGradFuncImpl : public OpFuncImpl {
 public:
  std:: vector<ShapeVector> InferShape(const Primitive *primitive,
                                                                                 const std::vector<OpArgBase *> &input_args) const override;
  TypePtr InferType(const Primitive *primitive, const std::vector<OpArgBase *> &input_args) const override;

};

}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CORE_OPS_OPS_FUNC_IMPL_AVG_POOL_3D_GRAD_H_
