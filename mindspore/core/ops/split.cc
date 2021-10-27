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

#include "ops/split.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

#include "abstract/infer_functions.h"
#include "abstract/utils.h"
#include "abstract/param_validator.h"
#include "utils/shape_utils.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <numeric>


namespace mindspore {
namespace ops {
void Split::Init(const int64_t axis, const int64_t output_num) {
  this->set_axis(axis);
  this->set_output_num(output_num);
}

void Split::set_size_splits(const std::vector<int64_t> &size_splits) {
  (void)this->AddAttr(kSizeSplits, MakeValue(size_splits));
}
void Split::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, MakeValue(axis)); }
void Split::set_output_num(const int64_t output_num) { (void)this->AddAttr(kOutputNum, MakeValue(output_num)); }

std::vector<int64_t> Split::get_size_splits() const {
  auto value_ptr = GetAttr(kSizeSplits);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

int64_t Split::get_axis() const {
  auto value_ptr = GetAttr(kAxis);
  return GetValue<int64_t>(value_ptr);
}

int64_t Split::get_output_num() const {
  auto value_ptr = GetAttr(kOutputNum);
  return GetValue<int64_t>(value_ptr);
}

namespace {
TuplePtr SplitInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(prim);
  const std::string op_name = prim->name();
  CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 1, op_name);
  MS_EXCEPTION_IF_NULL(input_args[0]);
  auto value_type = input_args[0]->BuildType();
  int64_t output_num_value = GetValue<int64_t>(prim->GetAttr("output_num"));
  std::vector<TypePtr> type_tuple;
  for (int64_t i = 0; i < output_num_value; ++i) {
    type_tuple.push_back(value_type);
  }
  return std::make_shared<Tuple>(type_tuple);
}

abstract::TupleShapePtr SplitInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const std::string op_name = primitive->name();
  abstract::AbstractTensorPtr input_x =  abstract::CheckArg<abstract::AbstractTensor>(op_name, input_args, 0);
  auto x_shape = input_x->shape()->shape();
  auto x_shape_min = input_x->shape()->min_shape();
  if (x_shape_min.empty()) {
    x_shape_min = x_shape;
  }
  auto x_shape_max = input_x->shape()->max_shape();
  if (x_shape_max.empty()) {
    x_shape_max = x_shape;
  }
  int64_t rank = SizeToLong(x_shape.size());

  auto axis = primitive->GetAttr("axis");
  int64_t axis_value =abstract::CheckAxis(op_name, axis, -(rank + 1), rank);
  uint64_t axis_value_pos = LongToUlong(abstract::GetPositiveAxis(axis_value, LongToSize(rank)));
  int64_t output_num_value = GetValue<int64_t>(primitive->GetAttr("output_num"));
  if ((x_shape[axis_value_pos] != abstract::Shape::SHP_ANY) && (x_shape[axis_value_pos] % output_num_value != 0)) {
    MS_LOG(EXCEPTION) << "x_shape[" << axis_value_pos << "] = " << x_shape[axis_value_pos]
                      << " must be divisible by output_num = " << output_num_value;
  }

  auto output_shape = x_shape;
  if (output_shape[axis_value_pos] != abstract::Shape::SHP_ANY) {
    output_shape[axis_value_pos] = static_cast<int>(x_shape[axis_value_pos] / output_num_value);
  }
  auto output_shape_min = x_shape_min;
  output_shape_min[axis_value_pos] = static_cast<int>(x_shape_min[axis_value_pos] / output_num_value);
  auto output_shape_max = x_shape_max;
  output_shape_max[axis_value_pos] = static_cast<int>(x_shape_max[axis_value_pos] / output_num_value);

  std::vector<abstract::BaseShapePtr> shape_list;
  for (int64_t i = 0; i < output_num_value; ++i) {
    shape_list.push_back(std::make_shared<abstract::Shape>(output_shape, output_shape_min, output_shape_max));
  }
  return std::make_shared<abstract::TupleShape>(shape_list);
}
} // namespace
AbstractBasePtr SplitInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  return abstract::MakeAbstract(SplitInferShape(primitive, input_args), SplitInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(Split, prim::kPrimSplit, SplitInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
