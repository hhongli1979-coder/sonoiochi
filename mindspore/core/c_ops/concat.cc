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

#include <map>
#include <string>
#include "c_ops/concat.h"
#include "c_ops/op_utils.h"
#include "utils/check_convert_utils.h"
namespace mindspore {

void Concat::Init(const int64_t axis) { this->set_axis(axis); }
int64_t Concat::get_axis() const {
  auto value_ptr = this->GetAttr(kAxis);
  return GetValue<int64_t>(value_ptr);
}

void Concat::set_axis(const int64_t axis) {
  this->AddAttr(kAxis, MakeValue(CheckAndConvertUtils::CheckInteger(kAxis, axis, kGreaterEqual, 0, this->name())));
}

AbstractBasePtr ConcatInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                            const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim = primitive->cast<PrimConcatPtr>();
  MS_EXCEPTION_IF_NULL(prim);
  auto prim_name = prim->name();
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kGreaterEqual, 1, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }

  auto input0 = input_args[0]->cast<abstract::AbstractTensorPtr>();
  MS_EXCEPTION_IF_NULL(input0);
  auto input0_shape =
    CheckAndConvertUtils::ConvertShapePtrToShape("input0 shape", input0->BuildShape(), prim_name);
  auto input0_rank = SizeToLong(input0_shape.size());
  auto axis = prim->get_axis();
  CheckAndConvertUtils::CheckInRange<int64_t>("Concat axis", axis, kIncludeBoth, {-input0_rank - 1, input0_rank},
                                              prim_name);
  axis = axis < 0 ? axis + input0_rank : axis;

  std::map<std::string, TypePtr> types;
  types.emplace("input0", input0->BuildType());
  int64_t all_shp = input0_shape[axis];
  for (size_t i = 1; i < input_args.size(); ++i) {
    std::string inputi = "input" + std::to_string(i);
    auto inputi_shape =
      CheckAndConvertUtils::ConvertShapePtrToShape(inputi + " shape", input_args[i]->BuildShape(), prim_name);
    CheckAndConvertUtils::CheckInteger(inputi + " shape rank", inputi_shape.size(), kEqual, input0_shape.size(),
                                       prim_name);
    for (int64_t j = 0; j < input0_rank; ++j) {
      if (j != axis && inputi_shape[j] != input0_shape[j]) {
        MS_LOG(EXCEPTION) << "input " << i << " shape in input can not concat with first input.";
      }
    }
    all_shp = all_shp == -1 || inputi_shape[axis] == -1 ? -1 : all_shp + inputi_shape[axis];
    types.emplace(inputi, input_args[i]->BuildType());
  }
  auto infer_type = CheckAndConvertUtils::CheckTensorTypeSame(types, common_valid_types, prim->name());
  auto ret_shape = input0_shape;
  ret_shape[axis] = all_shp;
  return std::make_shared<abstract::AbstractTensor>(TypeIdToType(infer_type),
                                                    std::make_shared<abstract::Shape>(ret_shape));
}

REGISTER_PRIMITIVE_EVAL_IMPL(Concat, prim::kPrimConcat, ConcatInfer);
REGISTER_PRIMITIVE_C(kNameConcat, Concat);
}  // namespace mindspore
