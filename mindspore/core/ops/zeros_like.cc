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

#include <vector>
#include <set>
#include <map>
#include <string>
#include <memory>

#include "ops/zeros_like.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
AbstractBasePtr ZerosLikeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                               const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::string op_name = primitive->name();
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 1, op_name);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto input_x = input_args[0]->cast<abstract::AbstractTensorPtr>();
  if (input_x == nullptr) {
    MS_EXCEPTION(TypeError) << "Operator " << op_name << " input[" << 0 << "] should be tensor "
                            << ", but got " << input_args[0]->BuildType()->ToString() << ".";
  }
  MS_EXCEPTION_IF_NULL(input_x->shape());
  auto x_shape = input_x->shape()->shape();
  auto x_shape_min = input_x->shape()->min_shape();
  if (x_shape_min.empty()) {
    x_shape_min = x_shape;
  }
  auto x_shape_max = input_x->shape()->max_shape();
  if (x_shape_max.empty()) {
    x_shape_max = x_shape;
  }
  auto output_shape = std::make_shared<abstract::Shape>(x_shape, x_shape_min, x_shape_max);
  return std::make_shared<abstract::AbstractTensor>(input_x->element(), output_shape);
}
REGISTER_PRIMITIVE_EVAL_IMPL(ZerosLike, prim::kPrimZerosLike, ZerosLikeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
