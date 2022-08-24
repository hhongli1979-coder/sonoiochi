/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include <set>
#include <utility>
#include "ops/pad_v3.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t nTwo = 2;
abstract::ShapePtr PadV3InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto paddings = input_args[1]->BuildValue();
  MS_EXCEPTION_IF_NULL(paddings);
  std::vector<int64_t> paddings_arg;
  if (paddings->isa<tensor::Tensor>()) {
    paddings_arg = CheckAndConvertUtils::CheckTensorIntValue("paddings value", paddings, prim_name);
  } else if (paddings->isa<Int64Imm>() || paddings->isa<Int32Imm>()) {
    auto paddings_int = GetValue<int64_t>(paddings);
    paddings_arg.push_back(int64_t(paddings_int));
  } else {
    paddings_arg = CheckAndConvertUtils::CheckTupleInt("paddings tuple value", paddings, prim_name);
  }
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  int64_t size = SizeToLong(x_shape.size());
  int64_t paddings_size = SizeToLong(paddings_arg.size());
  bool flag = true;
  std::vector<int64_t> paddings_val;
  if (paddings_size == 1) {
    auto mode_str = GetValue<std::string>(primitive->GetAttr("mode"));
    if (mode_str == "constant") {
      MS_EXCEPTION(ValueError) << "For" << prim_name << "'s "
                               << "constant mode not support paddings size 1";
    }
    paddings_size = (size - nTwo) * nTwo;
    if (paddings_size <= 0) {
      MS_EXCEPTION(ValueError) << "For" << prim_name << "'s "
                               << "Input dimension too small";
    }
    for (int64_t i = 0; i < paddings_size; ++i) {
      paddings_val.push_back(int64_t(paddings_arg[LongToSize(0)]));
    }
    flag = false;
  }
  if (paddings_size % nTwo == 1) {
    MS_EXCEPTION(ValueError) << "For" << prim_name << "'s "
                             << "Padding length must be divisible by 2 or equal to 1";
  }
  if (paddings_size / nTwo > size) {
    MS_EXCEPTION(ValueError) << "For" << prim_name << "'s "
                             << "Padding length too large";
  }
  if (flag) {
    for (int64_t i = 0; i < paddings_size; ++i) {
      paddings_val.push_back(int64_t(paddings_arg[LongToSize(i)]));
    }
  }
  auto paddings_contiguous = GetValue<bool>(primitive->GetAttr("paddings_contiguous"));
  if (paddings_contiguous == false) {
    std::vector<int64_t> tmp = paddings_val;
    for (int64_t i = 0; i < paddings_size; ++i) {
      if (i % nTwo == 0) {
        paddings_val[i] = tmp[i / nTwo];
      } else {
        paddings_val[i] = tmp[(i + paddings_size) / nTwo];
      }
    }
  }
  primitive->set_attr("padding_switched", MakeValue(paddings_val));
  std::vector<std::pair<int64_t, int64_t>> paddings_attr;
  for (int64_t i = 0; i < size; ++i) {
    if (nTwo * i >= paddings_size) {
      paddings_attr.push_back(std::make_pair(int64_t(0), int64_t(0)));
    } else {
      paddings_attr.push_back(
        std::make_pair(paddings_val[LongToSize(nTwo * i)], paddings_val[LongToSize(nTwo * i + 1)]));
    }
  }
  std::vector<int64_t> out_shape;
  for (int64_t i = 0; i < size; ++i) {
    int64_t now_dim_size = x_shape[LongToSize(i)] + paddings_attr[LongToSize(size - i - 1)].first +
                           paddings_attr[LongToSize(size - i - 1)].second;
    if (now_dim_size < 0) {
      MS_EXCEPTION(ValueError) << "For" << prim_name << "'s "
                               << "Output size should be larger than 0";
    }
    (void)out_shape.emplace_back(now_dim_size);
  }
  auto min_shape = out_shape;
  auto max_shape = out_shape;
  return std::make_shared<abstract::Shape>(out_shape, min_shape, max_shape);
}

TypePtr PadV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  std::map<std::string, TypePtr> args = {{"infer", input_args[0]->BuildType()}};
  return CheckAndConvertUtils::CheckTensorTypeSame(args,
                                                   {kInt, kInt8, kInt16, kInt32, kInt64, kUInt, kUInt8, kUInt16, kFloat,
                                                    kFloat16, kFloat32, kFloat64, kComplex64, kComplex128},
                                                   prim->name());
}
}  // namespace

AbstractBasePtr PadV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
  const int64_t kInputNum = 2;
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  auto infer_type = PadV3InferType(primitive, input_args);
  auto infer_shape = PadV3InferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

bool PadV3::get_paddings_contiguous() const { return GetValue<bool>(GetAttr("paddings_contiguous")); }
std::string PadV3::get_mode() const { return GetValue<string>(GetAttr("mode")); }
std::vector<int64_t> PadV3::get_paddings() const { return GetValue<std::vector<int64_t>>(GetAttr("padding_switched")); }
// MIND_API_BASE_IMPL(PadV3, PrimitiveC, BaseOperator);
MIND_API_OPERATOR_IMPL(PadV3, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(PadV3, prim::kPrimPadV3, PadV3Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
