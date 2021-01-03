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

#include "c_ops/unpack.h"

namespace mindspore {
namespace {
AbstractBasePtr UnpackInfer(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto unpack_prim = primitive->cast<PrimUnpackPtr>();
  MS_EXCEPTION_IF_NULL(unpack_prim);
  auto prim_name = unpack_prim->name();
  std::vector<int64_t> infer_shape;
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShape("x_shape", input_args[0]->BuildShape(), prim_name);
  int64_t dim = x_shape.size();
  int64_t axis = unpack_prim->get_axis();
  CheckAndConvertUtils::CheckInRange("axis", axis, kIncludeLeft, {-dim, dim}, prim_name);
  int64_t output_num = x_shape[axis];
  CheckAndConvertUtils::CheckInteger("output_num", output_num, kGreaterThan, 0, prim_name);
  int64_t output_vaild_check = x_shape[axis] - output_num;
  CheckAndConvertUtils::CheckInteger("output_vaild_check", output_vaild_check, kEqual, 0, prim_name);
  for (int64_t i = 0; i < (int64_t)x_shape.size(); i++) {
    if (i != axis) {
      infer_shape.push_back(x_shape[i]);
    }
  }
  AbstractBasePtrList output;
  for (int64_t i = 0; i < output_num; i++) {
    auto infer_type = input_args[i]->BuildType()->cast<TensorTypePtr>()->element();
    auto outputs = std::make_shared<abstract::AbstractTensor>(infer_type, infer_shape);
    output.push_back(outputs);
  }
  return std::make_shared<abstract::AbstractTuple>(output);
}
}  // namespace

void Unpack::Init(const int64_t axis) { this->set_axis(axis); }
void Unpack::set_axis(const int64_t axis) { AddAttr(kAxis, MakeValue(axis)); }
int64_t Unpack::get_axis() const {
  auto value_ptr = this->GetAttr(kAxis);
  return GetValue<int64_t>(value_ptr);
}

AbstractBasePtr UnpackInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  return std::make_shared<abstract::AbstractTensor>(UnpackInfer(primitive, input_args));
}

REGISTER_PRIMITIVE_EVAL_IMPL(Unpack, prim::kPrimUnpack, UnpackInfer);
REGISTER_PRIMITIVE_C(kNameUnpack, Unpack);
}  // namespace mindspore
