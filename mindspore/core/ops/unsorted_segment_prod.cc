/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "ops/unsorted_segment_prod.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr UnsortedSegmentProdInferShape(const PrimitivePtr &primitive,
                                                 const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("x_shape", SizeToLong(x_shape.size()), kGreaterThan, 0, prim_name);
  auto segment_ids_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
  (void)CheckAndConvertUtils::CheckInteger("segment_ids_shape", SizeToLong(segment_ids_shape.size()), kEqual, 1,
                                           prim_name);
  if (x_shape[0] != -1) {
    (void)CheckAndConvertUtils::CheckInteger("x and segment_ids shape[0]", x_shape[0], kEqual, segment_ids_shape[0],
                                             prim_name);
  }

  auto num_segments_value = input_args[kInputIndex2]->BuildValue();
  int64_t num_segments = 0;
  // 3rd input is a Tensor when UnsortedSegmentProd is a dynamic shape operator
  if (input_args[kInputIndex2]->isa<abstract::AbstractTensor>()) {
    auto axis = input_args[kInputIndex2]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(axis);
    auto num_segment_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(axis->BuildShape())[kShape];
    std::cout << "###num_segment_shape_size:" << num_segment_shape.size() << '\n';
    for (auto i : num_segment_shape) std::cout << "###num_segment_shape:" << i << '\n';
    if (num_segment_shape.size() > 1 || (num_segment_shape.size() == 1 && num_segment_shape[0] != 1)) {
      MS_EXCEPTION(TypeError) << "the type of `num_segments` should be int.";
    }

    auto axis_value_ptr = axis->BuildValue();
    MS_EXCEPTION_IF_NULL(axis_value_ptr);
    auto axis_tensor = axis_value_ptr->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(axis_tensor);
    num_segments = *static_cast<int64_t *>(axis_tensor->data_c());
    std::cout << "###num_segments:" << num_segments << '\n';
    if (num_segments < 0) {
      MS_EXCEPTION(ValueError) << "num_segments should be an int and must > 0 .";
    }

  } else if (input_args[kInputIndex2]->isa<abstract::AbstractScalar>()) {
    auto axis = input_args[kInputIndex2]->cast<abstract::AbstractScalarPtr>();
    if (!input_args[kInputIndex2]->BuildValue()->isa<IntergerImm>()) {
      MS_EXCEPTION(TypeError) << "the type of `num_segments` should be int";
    }
    num_segments = GetValue<int64_t>(axis->BuildValue());
    if (num_segments < 0) {
      MS_EXCEPTION(ValueError) << "num_segments should be an int and must > 0 .";
    }
  } else {
    MS_EXCEPTION(TypeError) << "The DropoutDoMask's keep_prop input must be a float number or tensor.";
  }

  auto shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto in_shape = shape_map[kShape];
  auto min_shape = shape_map[kMinShape];
  auto max_shape = shape_map[kMaxShape];
  std::cout << "\n*********************" << num_segments << '\n';
  (void)CheckAndConvertUtils::CheckInteger("num_segments should be an int and must > 0 ", num_segments, kGreaterThan, 0,
                                           prim_name);
  in_shape[0] = num_segments;

  if (min_shape.size() != 0 && max_shape.size() != 0) {
    min_shape[0] = num_segments;
    max_shape[0] = num_segments;
    return std::make_shared<abstract::Shape>(in_shape, min_shape, max_shape);
  }
  return std::make_shared<abstract::Shape>(in_shape);
}

TypePtr UnsortedSegmentProdInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto x_type = input_args[0]->BuildType();
  auto segment_ids_type = input_args[kInputIndex1]->BuildType();
  auto num_segments_type = input_args[kInputIndex2]->BuildType();
  // std::cout<<"\n########"<<num_segments_type<<'\n';
  MS_EXCEPTION_IF_NULL(x_type);
  if (!x_type->isa<TensorType>()) {
    MS_EXCEPTION(TypeError) << "The " << prim_name << "'s "
                            << " input must be tensor type but got " << x_type->ToString();
  }
  std::set<TypePtr> check_list_x = {kFloat16, kFloat32, kInt32};
  std::set<TypePtr> check_list_segment_ids = {kInt32};
  std::set<TypePtr> int_types = {kInt8, kInt16, kInt32, kInt64};
  CheckAndConvertUtils::CheckTensorTypeValid("input_x", x_type, check_list_x, prim_name);
  CheckAndConvertUtils::CheckTensorTypeValid("segment_ids", segment_ids_type, check_list_segment_ids, prim_name);
  CheckAndConvertUtils::CheckTypeValid("the type of `num_segments` should be int.", num_segments_type, int_types,
                                       prim_name);

  return x_type;
}
}  // namespace

AbstractBasePtr UnsortedSegmentProdInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 3;
  (void)CheckAndConvertUtils::CheckInputArgs(input_args, kGreaterEqual, kInputNum, primitive->name());
  auto type = UnsortedSegmentProdInferType(primitive, input_args);
  auto shape = UnsortedSegmentProdInferShape(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(UnsortedSegmentProd, prim::kPrimUnsortedSegmentProd, UnsortedSegmentProdInfer, nullptr,
                             true);
}  // namespace ops
}  // namespace mindspore
