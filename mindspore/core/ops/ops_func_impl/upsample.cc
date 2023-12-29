/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "ops/ops_func_impl/upsample.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
void InferShapeFromSize(const PrimitivePtr &primitive, const AbstractBasePtr &input_args,
                        std::vector<int64_t> &output_shape, const size_t size_ele_num) {
  auto size_array_opt = GetArrayValue<int64_t>(input_args);
  if (!size_array_opt.has_value()) {
    return;
  }

  auto size_array = size_array_opt.value();
  MS_CHECK_VALUE(size_array.size() == size_ele_num,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("the number of size", SizeToLong(size_array.size()),
                                                             kEqual, SizeToLong(size_ele_num), primitive));
  for (size_t i = 0; i < size_array.size(); ++i) {
    if (!size_array.IsValueUnknown(i)) {
      MS_CHECK_VALUE(size_array[i] > 0, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                          "size value", size_array[i], kGreaterThan, 0, primitive));
      output_shape[i + kDim2] = size_array[i];
    }
  }
}

void InferShapeFromScales(const PrimitivePtr &primitive, const AbstractBasePtr &input_args,
                          std::vector<int64_t> &output_shape, const ShapeVector &x_shape, const size_t size_ele_num) {
  if (IsDynamicRank(x_shape)) {
    return;
  }
  auto scales_array_opt = GetArrayValue<float>(input_args);
  if (!scales_array_opt.has_value()) {
    return;
  }

  auto scales_array = scales_array_opt.value();
  MS_CHECK_VALUE(scales_array.size() == size_ele_num,
                 CheckAndConvertUtils::FormatCheckIntegerMsg("the number of size", SizeToLong(scales_array.size()),
                                                             kEqual, SizeToLong(size_ele_num), primitive));
  for (size_t i = 0; i < scales_array.size(); ++i) {
    if (!scales_array.IsValueUnknown(i)) {
      MS_CHECK_VALUE(scales_array[i] > 0, CheckAndConvertUtils::FormatCheckIntegerMsg(
                                            "size value", scales_array[i], kGreaterThan, 0, primitive));
      if (x_shape[i + kDim2] != abstract::Shape::kShapeDimAny) {
        output_shape[i + kDim2] = static_cast<int64_t>(floor(x_shape[i + kDim2] * scales_array[i]));
      }
    }
  }
}

size_t GetAttrNoneIndex(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                        const size_t size_idx, const size_t scale_idx) {
  auto prim_name = primitive->name();
  auto is_output_size_none = input_args[size_idx]->GetType()->type_id() == kMetaTypeNone;
  auto is_scales_none = input_args[scale_idx]->GetType()->type_id() == kMetaTypeNone;
  if (is_output_size_none && is_scales_none) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', either output_size or scales should be defined.";
  } else if (!is_output_size_none && !is_scales_none) {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', only one of output_size or scales should be defined.";
  } else if (is_output_size_none) {
    return size_idx;
  } else {
    return scale_idx;
  }
}

BaseShapePtr UpsampleInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                                const size_t image_rank, const size_t size_ele_num) {
  auto image_shape_vec = input_args[0]->GetShape()->GetShapeVector();
  auto prim_name = primitive->name();
  std::vector<int64_t> output_shape(image_rank, abstract::Shape::kShapeDimAny);
  if (!IsDynamicRank(image_shape_vec)) {
    output_shape[kDim0] = image_shape_vec[kDim0];
    output_shape[kDim1] = image_shape_vec[kDim1];
  }
  MS_LOG(ERROR) << "UpsampleInferShape0: " << prim_name;
  size_t none_idx = GetAttrNoneIndex(primitive, input_args, kInputIndex1, kInputIndex2);
  if (none_idx == kInputIndex2) {
    InferShapeFromSize(primitive, input_args[kInputIndex1], output_shape, size_ele_num);
  } else if (none_idx == kInputIndex1) {
    InferShapeFromScales(primitive, input_args[kInputIndex2], output_shape, image_shape_vec, size_ele_num);
  } else {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', something unexpected happened.";
  }

  return std::make_shared<abstract::Shape>(output_shape);
}

void Upsample3DTensorCheck(const PrimitivePtr &primitive, const AbstractBasePtr &input_args, const size_t image_rank) {
  auto image_shape_vec = input_args->GetShape()->GetShapeVector();
  if (!IsDynamicRank(image_shape_vec)) {
    MS_CHECK_VALUE(image_shape_vec.size() == image_rank,
                   CheckAndConvertUtils::FormatCheckIntegerMsg("image rank", SizeToLong(image_shape_vec.size()), kEqual,
                                                               SizeToLong(image_rank), primitive));
  }
  std::vector<TypeId> validType = {kNumberTypeFloat16, kNumberTypeFloat32, kNumberTypeFloat64, kNumberTypeBFloat16};
  auto tensor_type = input_args->GetType()->cast<TensorTypePtr>();
  auto real_type = tensor_type->element()->type_id();
  MS_LOG(ERROR) << "UpsampleInferShape: " << real_type;
  if (std::find(validType.begin(), validType.end(), real_type) == validType.end()) {
    MS_EXCEPTION(TypeError) << "For '" << primitive->name()
                            << "', input[0] type should be float16 or float32 or float64 or bfloat16.";
  }
}

void Upsample3DGradCheck(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args,
                         const size_t image_rank, const size_t size_ele_num) {
  Upsample3DTensorCheck(primitive, input_args[0], image_rank);
  auto image_shape_vec = input_args[0]->GetShape()->GetShapeVector();
  auto prim_name = primitive->name();
  std::vector<int64_t> y_shape(image_rank, abstract::Shape::kShapeDimAny);

  size_t none_idx = GetAttrNoneIndex(primitive, input_args, kInputIndex2, kInputIndex3);
  auto input_size_array_opt = GetArrayValue<int64_t>(input_args[1]);
  if (!input_size_array_opt.has_value()) {
    return;
  }
  auto input_size_array = input_size_array_opt.value();
  MS_CHECK_VALUE(
    input_size_array.size() == image_rank,
    CheckAndConvertUtils::FormatCheckIntegerMsg("the number of input_size", SizeToLong(input_size_array.size()), kEqual,
                                                SizeToLong(image_rank), primitive));
  for (size_t i = 0; i < input_size_array.size(); ++i) {
    if (!input_size_array.IsValueUnknown(i)) {
      MS_CHECK_VALUE(input_size_array[i] > 0,
                     CheckAndConvertUtils::FormatCheckIntegerMsg("size value", input_size_array[i],
                                                                 kGreaterThan, 0, primitive));
    }
  }
  y_shape[kDim0] = input_size_array[kDim0];
  y_shape[kDim1] = input_size_array[kDim1];

  if (none_idx == kInputIndex3) {
    InferShapeFromSize(primitive, input_args[kInputIndex2], y_shape, size_ele_num);
  } else if (none_idx == kInputIndex2) {
    InferShapeFromScales(primitive, input_args[kInputIndex3], y_shape, input_size_array.ToVector(), size_ele_num);
  } else {
    MS_EXCEPTION(ValueError) << "For '" << prim_name << "', something unexpected happened.";
  }
  if (IsDynamicRank(image_shape_vec)) {
    return;
  }
  for (size_t i = 0; i < image_rank; ++i) {
    if (y_shape[i] != abstract::Shape::kShapeDimAny && image_shape_vec[i] != abstract::Shape::kShapeDimAny &&
        y_shape[i] != image_shape_vec[i]) {
      MS_EXCEPTION(ValueError) << "For '" << prim_name
                               << "', The shape of grad, which is the same as that of output, is "
                               << std::to_string(image_shape_vec[i]) << ", but the shape of output is ("
                               << std::to_string(y_shape[i]) << ").";
    }
  }
}
}  // namespace ops
}  // namespace mindspore
