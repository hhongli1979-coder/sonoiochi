
/**
 * Copyright 2020-2022 Huawei Technologies Co., Ltd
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

#include "ops/shuffle_channel.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
abstract::ShapePtr ShuffleChannelInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) { 
  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  ShapeVector out_shape;
  int64_t group = GetValue<int64_t>(primitive->GetAttr("group"));
  /*
    view the shape to n g c/g h*w,and transpose dim 1 and dim 2
  */
  auto input_shape_ = shape_map[kShape];
  int64_t b = input_shape_[0];
  int64_t c = input_shape_[1];
  int64_t h = input_shape_[2];
  int64_t w = input_shape_[3];
  out_shape.push_back(b);
  out_shape.push_back(group);
  out_shape.push_back(c / group);
  out_shape.push_back(h*w);
  return std::make_shared<abstract::Shape>(out_shape);
}

TypePtr ShuffleChannelInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args){
  auto x_dtype = input_args[0]->BuildType();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("x", x_dtype, valid_types, prim->name());

  return x_dtype;
}
AbstractBasePtr ShuffleChannelInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, 
                                    const std::vector<abstract::AbstractBasePtr> &input_args){
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  // 定义输入个数的常量值
  const int64_t kInputsNum = 1;
  // 校验输入个数
  CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputsNum, primitive->name());
  auto type = ShuffleChannelInferType(primitive, input_args);
  auto shape = ShuffleChannelInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}

MIND_API_OPERATOR_IMPL(ShuffleChannel, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(ShuffleChannel, prim::kPrimShuffleChannel, ShuffleChannelInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
