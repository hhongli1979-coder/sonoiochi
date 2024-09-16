/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "infer/rotated_iou.h"

#include <map>
#include <memory>
#include <set>

#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "abstract/ops/op_infer.h"
#include "abstract/ops/primitive_infer_map.h"
#include "abstract/utils.h"
#include "base/base.h"
#include "ir/anf.h"
#include "ir/dtype/number.h"
#include "ir/primitive.h"
#include "mindapi/base/shape_vector.h"
#include "mindapi/helper.h"
#include "mindspore/ops/op_def/image_ops.h"
#include "mindspore/ops/op_def/op_name.h"
#include "ops/primitive_c.h"
#include "utils/check_convert_utils.h"
#include "utils/convert_utils_base.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"

namespace mindspore {
namespace ops {
namespace {
constexpr int64_t kIOUInputNums = 2;
constexpr size_t kIOUInputDims = 2;
constexpr size_t kCoordinatesIndex = 1;
constexpr int64_t kCoordinatesSize = 4;
}  // namespace
MIND_API_OPERATOR_IMPL(RotatedIou, BaseOperator);
class RotatedIouInfer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    auto prim_name = primitive->name();
    (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, kIOUInputNums,
                                             prim_name);
    (void)CheckAndConvertUtils::CheckArgsType(prim_name, input_args, kInputIndex0, kObjectTypeTensorType);
    (void)CheckAndConvertUtils::CheckArgsType(prim_name, input_args, kInputIndex1, kObjectTypeTensorType);

    auto boxes_shape_ptr = input_args[kInputIndex0]->GetShape();
    MS_EXCEPTION_IF_NULL(boxes_shape_ptr);
    auto query_shape_ptr = input_args[kInputIndex1]->GetShape();
    MS_EXCEPTION_IF_NULL(query_shape_ptr);

    auto boxes_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(boxes_shape_ptr);
    auto query_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(query_shape_ptr);

    auto boxes_shp = boxes_shape_map[kShape];
    auto query_shp = query_shape_map[kShape];

    ShapeVector ret_shape = {boxes_shp[0], boxes_shp[2], query_shp[2]};
    return std::make_shared<abstract::Shape>(ret_shape);
  }

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override {
    MS_EXCEPTION_IF_NULL(primitive);
    return kFloat32;
  }
};

abstract::AbstractBasePtr RoatedIouInferFunc(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                          const std::vector<abstract::AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  RotatedIouInfer infer;
  auto shape = infer.InferShape(primitive, input_args);
  auto type = infer.InferType(primitive, input_args);
  return abstract::MakeAbstract(shape, type);
}

REGISTER_PRIMITIVE_OP_INFER_IMPL(RotatedIou, prim::kPrimRotatedIou, RotatedIouInfer, false);
}  // namespace ops
}  // namespace mindspore
