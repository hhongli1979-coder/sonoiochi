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

#include "ops/fusion/slice_fusion.h"
#include <string>
#include "mindapi/base/shared_ptr.h"
#include "mindapi/ir/value.h"
#include "ops/op_name.h"
#include "ops/primitive_c.h"
#include "ops/op_utils.h"
#include "utils/log_adapter.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore {
namespace ops {
MIND_API_OPERATOR_IMPL(SliceFusion, BaseOperator);
void SliceFusion::Init(const std::vector<int64_t> &axes) { this->set_axes(axes); }

void SliceFusion::set_axes(const std::vector<int64_t> &axes) { (void)this->AddAttr(kAxes, api::MakeValue(axes)); }

std::vector<int64_t> SliceFusion::get_axes() const {
  auto value_ptr = GetAttr(kAxes);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<std::vector<int64_t>>(value_ptr);
}

namespace {
constexpr size_t kSliceInputNum = 3;
std::vector<int64_t> InferImplSliceFuncCalInputValue(const PrimitivePtr &primitive, const ValuePtr &input_value) {
  std::vector<int64_t> tmp_input;
  MS_EXCEPTION_IF_NULL(input_value);
  if (input_value->isa<tensor::Tensor>()) {
    tmp_input = CheckAndConvertUtils::CheckTensorIntValue("slice args value", input_value, primitive->name());
  } else if (input_value->isa<ValueTuple>()) {
    tmp_input = CheckAndConvertUtils::CheckTupleInt("slice args value", input_value, primitive->name());
  } else if (input_value->isa<ValueList>()) {
    tmp_input = CheckAndConvertUtils::CheckListInt("slice args value", input_value, primitive->name());
  } else {
    MS_EXCEPTION(TypeError) << "For Slice, the begin and size must be Tuple or List.";
  }

  return tmp_input;
}

ShapeVector GetOutputShape(const ShapeVector &input_size_shape, const ShapeVector &input_begin_shape,
                           const ShapeVector &input_x_shape, bool is_inputx_dyn) {
  ShapeVector out_shape = {};
  bool is_size_dyn_rank = IsDynamicRank(input_size_shape);
  if (is_size_dyn_rank) {
    out_shape.push_back(abstract::Shape::kShapeRankAny);
    return out_shape;
  }

  bool is_size_dyn_shape = IsDynamic(input_size_shape);
  if (is_size_dyn_shape) {
    if (!is_inputx_dyn) {
      for (uint32_t i = 0; i < input_x_shape.size(); i++) {
        out_shape.push_back(-1);
      }
      return out_shape;
    }

    bool is_begin_dynamic_rank = IsDynamicRank(input_begin_shape);
    if (is_begin_dynamic_rank) {
      out_shape.push_back(abstract::Shape::kShapeRankAny);
      return out_shape;
    }

    bool is_begin_dyn_shape = IsDynamic(input_begin_shape);
    if (is_begin_dyn_shape) {
      for (uint32_t i = 0; i < input_begin_shape.size(); i++) {
        out_shape.push_back(-1);
      }
      return out_shape;
    }
  }

  for (int64_t i = 0; i < input_size_shape[0]; i++) {
    out_shape.push_back(-1);
  }
  return out_shape;
}

abstract::ShapePtr SliceFusionInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_CHECK_FAIL(input_args.size() == kSliceInputNum, "Slice inputs num error");
  auto input_x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto input_begin_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex1]->BuildShape());
  auto input_size_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex2]->BuildShape());
  auto input_x_shape = input_x_shape_map[kShape];
  auto input_begin_value_ptr = input_args[kInputIndex1]->BuildValue();
  auto input_size_value_ptr = input_args[kInputIndex2]->BuildValue();
  auto input_begin_shape = input_begin_shape_map[kShape];
  auto input_size_shape = input_size_shape_map[kShape];

  bool is_inputx_dyn = IsDynamic(input_x_shape);
  ShapeVector out_shape = {};

  if (!IsValueKnown(input_begin_value_ptr) && IsValueKnown(input_size_value_ptr)) {
    auto tmp_input = InferImplSliceFuncCalInputValue(primitive, input_size_value_ptr);
    for (size_t i = 0; i < tmp_input.size(); i++) {
      out_shape.push_back(-1);
    }
    return std::make_shared<abstract::Shape>(out_shape);
  }

  if (!IsValueKnown(input_size_value_ptr)) {
    if (input_size_shape.size() == 0) {
      out_shape.push_back(abstract::Shape::kShapeRankAny);
      return std::make_shared<abstract::Shape>(out_shape);
    }

    if (input_size_shape[0] < abstract::Shape::kShapeRankAny) {
      MS_EXCEPTION(ValueError) << "For Slice, check input_size_shape failed.";
    }

    out_shape = GetOutputShape(input_size_shape, input_begin_shape, input_x_shape, is_inputx_dyn);
    return std::make_shared<abstract::Shape>(out_shape);
  }

  auto input_begin_value = InferImplSliceFuncCalInputValue(primitive, input_begin_value_ptr);
  auto input_size_value = InferImplSliceFuncCalInputValue(primitive, input_size_value_ptr);
  auto rank = input_x_shape.size();
  if ((!is_inputx_dyn) && ((input_begin_value.size() != rank) || (input_size_value.size() != rank))) {
    MS_EXCEPTION(ValueError) << "For Slice, the shape of input|begin|size must be equal.";
  }
  (void)CheckAndConvertUtils::CheckPositiveVector("input_begin", input_begin_value, prim_name);

  auto axes = GetValue<std::vector<int64_t>>(primitive->GetAttr(kAxes));
  std::vector<int64_t> begin = input_begin_value;
  std::vector<int64_t> size = input_size_value;
  for (size_t i = 0; i < rank; ++i) {
    if (axes[i] < 0) {
      axes[i] += SizeToLong(rank);
    }
    (void)CheckAndConvertUtils::CheckInteger("axes of slice op", axes[i], kGreaterEqual, 0, prim_name);
    (void)CheckAndConvertUtils::CheckInteger("axes of slice op", axes[i], kLessThan, rank, prim_name);
    begin[axes[i]] = input_begin_value[i];
    size[axes[i]] = input_size_value[i];
  }
  for (size_t i = 0; i < rank; ++i) {
    if (input_x_shape[i] < 0) {
      continue;
    }
    if (begin[i] + size[i] > input_x_shape[i]) {
      MS_EXCEPTION(ValueError) << "For Slice, the sum of begin_shape[" << i << "] and size_shape[" << i
                               << "] must be no greater than input_x_shape[" << i << "].";
    }
    if (size[i] == -1) {
      size[i] = input_x_shape[i] - begin[i];
    }
  }
  return std::make_shared<abstract::Shape>(size);
}

TypePtr SliceFusionInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kGreaterEqual, 1,
                                           primitive->name());
  return input_args[0]->BuildType();
}
}  // namespace

class MIND_API SliceFusionInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    return SliceFusionInferShape(primitive, input_args);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    return SliceFusionInferType(primitive, input_args);
  }
};

REGISTER_PRIMITIVE_OP_INFER_IMPL(SliceFusion, prim::kPrimSliceFusion, SliceFusionInfer, false);
}  // namespace ops
}  // namespace mindspore
