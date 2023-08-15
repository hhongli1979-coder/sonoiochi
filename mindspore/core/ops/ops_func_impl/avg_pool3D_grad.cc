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

#include "ops/ops_func_impl/avg_pool3D_grad.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/ms_context.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace ops {
BaseShapePtr AvgPool3DGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                               const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x = input_args[kInputIndex0];
  MS_EXCEPTION_IF_NULL(x);
  BaseShapePtr base_shape = x->GetShape();
  MS_EXCEPTION_IF_NULL(base_shape);
  const auto &in_shape = base_shape->GetShapeVector();
  std::vector<ShapeVector> out_shapes;

  if (IsDynamicRank(in_shape)) {
    ShapeVector dyn_output(abstract::Shape::kShapeRankAny);
    return std::make_shared<abstract::Shape>(std::move(dyn_output));
  }

  MS_CHECK_VALUE(in_shape.size() == 5, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                         "rank of x", SizeToLong(in_shape.size()), kEqual, 5, primitive));

  if (std::any_of(in_shape.begin(), in_shape.end(), [](int64_t a) { return a < -1; })) {
    MS_LOG(EXCEPTION) << "Input shape should be DynamicShape with -1, but got (" << in_shape << ").";
  }

  return std::make_shared<abstract::Shape>(std::move(in_shape));
}

TypePtr AvgPool3DGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(primitive);
  auto op_name = primitive->name();
  const int64_t input_num = 2;
  (void)CheckAndConvertUtils::CheckInteger("input size", SizeToLong(input_args.size()), kEqual, input_num, op_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto grad_dtype = input_args.back()->GetType();
  std::set<TypePtr> valid_types = {kFloat16, kFloat32};
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  bool is_gpu = (context->get_param<std::string>(MS_CTX_DEVICE_TARGET) == kGPUDevice);
  if (is_gpu) {
    valid_types = {kFloat16, kFloat32, kFloat64};
  }
  return CheckAndConvertUtils::CheckTensorTypeValid("grad", grad_dtype, valid_types, op_name);
}

}  // namespace ops
}  // namespace mindspore
