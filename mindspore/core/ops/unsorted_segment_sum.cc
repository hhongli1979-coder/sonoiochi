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
#include "ops/unsorted_segment_sum.h"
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
abstract::ShapePtr UnsortedSegmentSumInferShape(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto x_shape_ptr = CheckAndConvertUtils::GetTensorInputShape("UnsortedSegmentSum", input_args, 0);
  auto segment_ids_shape_ptr = CheckAndConvertUtils::GetTensorInputShape("UnsortedSegmentSum", input_args, 1);
  auto x_shape = x_shape_ptr->shape();
  auto segment_ids_shape = segment_ids_shape_ptr->shape();
  std::vector<int64_t> output_shape;
  std::vector<int64_t> max_output_incoming;
  std::vector<int64_t> min_output_incoming;
  std::vector<int64_t> output_max_shape;
  std::vector<int64_t> output_min_shape;
  (void)CheckAndConvertUtils::CheckInteger("input_x size", SizeToLong(x_shape.size()), kGreaterThan, 0, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("segment_ids size", SizeToLong(segment_ids_shape.size()), kGreaterThan, 0,
                                           prim_name);
  CheckAndConvertUtils::Check("input_x size", int64_t(x_shape.size()), kGreaterEqual, int64_t(segment_ids_shape.size()),
                              prim_name);
  if ((x_shape.end() == find(x_shape.begin(), x_shape.end(), -1)) &&
      (segment_ids_shape.end() == find(segment_ids_shape.begin(), segment_ids_shape.end(), -1))) {
    for (size_t i = 0; i < LongToSize(segment_ids_shape.size()); ++i) {
      CheckAndConvertUtils::Check("Length of segment_ids with every dimension", segment_ids_shape[i], kEqual,
                                  x_shape[i], prim_name);
    }
  }
  auto num_segments_ptr = input_args[kInputIndex2]->BuildValue();
  if (num_segments_ptr->isa<tensor::Tensor>() || input_args[kInputIndex2]->isa<abstract::AbstractTensor>()) {
    MS_LOG(WARNING) << "1111111111";
    const std::set<TypePtr> valid_num_segments_types = {kInt32, kInt64};
    (void)CheckAndConvertUtils::CheckTensorTypeValid("num_segments", input_args[kInputIndex2]->BuildType(),
                                                     valid_num_segments_types, prim_name);
    output_shape.push_back(-1);
    MS_LOG(WARNING) << "2222222222";
  } else {
    MS_LOG(WARNING) << "333333333";
    (void)CheckAndConvertUtils::CheckInteger("segment_ids num_segments", GetValue<int64_t>(num_segments_ptr),
                                             kGreaterEqual, 1, prim_name);
    output_shape.push_back(GetValue<int64_t>(num_segments_ptr));
    MS_LOG(WARNING) << "4444444444";
  }
  for (size_t i = LongToSize(segment_ids_shape.size()); i < LongToSize(x_shape.size()); ++i) {
    MS_LOG(WARNING) << "55555555555";
    output_shape.push_back(x_shape[i]);
    MS_LOG(WARNING) << "66666666666";
  }
  if (input_args[kInputIndex2]->isa<abstract::AbstractTensor>()) {
    MS_LOG(WARNING) << "77777777777";
    auto min_value_ptr = input_args[kInputIndex2]->cast<abstract::AbstractTensorPtr>()->get_min_value();
    auto max_value_ptr = input_args[kInputIndex2]->cast<abstract::AbstractTensorPtr>()->get_max_value();
    MS_LOG(WARNING) << "888888888888";
    if (!min_value_ptr || !max_value_ptr) {
      MS_LOG(WARNING) << "999999999999";
      MS_EXCEPTION(ValueError) << "For UnsortedSegmentSum, inputs['num_segments'] min or max value is empty.";
    }
    MS_LOG(WARNING) << "aaaaaaaaaaaa";
    output_min_shape = GetValue<std::vector<int64_t>>(min_value_ptr);
    output_max_shape = GetValue<std::vector<int64_t>>(max_value_ptr);
    MS_LOG(WARNING) << "bbbbbbbbbbb" << output_min_shape;
    MS_LOG(WARNING) << "bbbbbbbbbbb" << output_max_shape;
  } else {
    if (num_segments_ptr->isa<tensor::Tensor>()) {
      MS_LOG(WARNING) << "cccccccccccc";
      MS_EXCEPTION(TypeError)
        << "For UnsortedSegmentSum, the dtype of 'num_segments' only support int type, when it is not a dynamic value.";
    }
    MS_LOG(WARNING) << "ddddddddddddd";
    output_min_shape.push_back(GetValue<int64_t>(num_segments_ptr));
    output_max_shape.push_back(GetValue<int64_t>(num_segments_ptr));
    MS_LOG(WARNING) << "eeeeeeeeeee:" << output_min_shape;
    MS_LOG(WARNING) << "fffffffffff:" << output_max_shape;
  }
  if (x_shape_ptr->IsDynamic()) {
    MS_LOG(WARNING) << "gggggggggg";
    min_output_incoming = x_shape_ptr->min_shape();
    max_output_incoming = x_shape_ptr->max_shape();
    MS_LOG(WARNING) << "mmmmmmmmmm";
  } else {
    MS_LOG(WARNING) << "nnnnnnnnnn";
    min_output_incoming = x_shape;
    max_output_incoming = x_shape;
    MS_LOG(WARNING) << "xxxxxxxxxx";
  }
  for (size_t i = LongToSize(segment_ids_shape.size()); i < LongToSize(max_output_incoming.size()); ++i) {
    output_min_shape.push_back(min_output_incoming[i]);
    output_max_shape.push_back(max_output_incoming[i]);
  }
  return std::make_shared<abstract::Shape>(output_shape, output_min_shape, output_max_shape);
}

TypePtr UnsortedSegmentSumInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const std::set<TypePtr> valid_segment_ids_types = {kInt32, kInt64};
  (void)CheckAndConvertUtils::CheckTensorTypeValid("segment_ids", input_args[kInputIndex1]->BuildType(),
                                                   valid_segment_ids_types, primitive->name());
  return CheckAndConvertUtils::CheckSubClass("input_x", input_args[0]->BuildType(), {kTensorType}, primitive->name());
}
}  // namespace

AbstractBasePtr UnsortedSegmentSumInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputIndex3, primitive->name());
  auto infer_type = UnsortedSegmentSumInferType(primitive, input_args);
  auto infer_shape = UnsortedSegmentSumInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(UnsortedSegmentSum, prim::kPrimUnsortedSegmentSum, UnsortedSegmentSumInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
