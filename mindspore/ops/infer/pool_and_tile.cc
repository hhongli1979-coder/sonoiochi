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

#include "infer/pool_and_tile.h"
#include <set>
#include <map>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindapi/helper.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {

abstract::ShapePtr PoolAndTileInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args_abs) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  auto output_shape_ptr = input_args_abs[2]->BuildValue();
  MS_EXCEPTION_IF_NULL(output_shape_ptr);
  auto output_shape = CheckAndConvertUtils::CheckTupleInt("input[output_shape]", output_shape_ptr, prim_name);
  return std::make_shared<abstract::Shape>(output_shape);
}

TypePtr PoolAndTileInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args_abs) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto x_type = CheckAndConvertUtils::GetTensorInputType(kNamePoolAndTile, input_args_abs, 0);
  const std::set<TypePtr> supported_types{kFloat32};
  (void)CheckAndConvertUtils::CheckSubClass("x", x_type, supported_types, kNamePoolAndTile);
  return x_type;
}
}  // namespace

bool PoolAndTile::GetDropLast() const {
  auto value_ptr = this->GetAttr("drop_last");
  return GetValue<bool>(value_ptr);
}
void PoolAndTile::Init(const bool drop_last) { (void)this->AddAttr("drop_last", api::MakeValue(drop_last)); }

AbstractBasePtr PoolAndTileInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                 const std::vector<AbstractBasePtr> &input_args_abs) {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_CHECK_FAIL(primitive->name() == kNamePoolAndTile, "The op name is not PoolAndTile.");
  const int64_t kInputNum = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args_abs, kEqual, kInputNum, kNamePoolAndTile);
  MS_EXCEPTION_IF_NULL(input_args_abs[0]);
  MS_EXCEPTION_IF_NULL(input_args_abs[1]);
  if (!input_args_abs[0]->isa<abstract::AbstractTensor>() || !input_args_abs[1]->isa<abstract::AbstractTensor>()) {
    MS_EXCEPTION(TypeError) << "For '" << kNamePoolAndTile << "', the input args must be tensor.";
  }
  auto infer_type = PoolAndTileInferType(primitive, input_args_abs);
  auto infer_shape = PoolAndTileInferShape(primitive, input_args_abs);
  auto abs = abstract::MakeAbstract(infer_shape, infer_type);
  MS_EXCEPTION_IF_NULL(abs);
  if (abs->isa<abstract::AbstractScalar>()) {
    return std::make_shared<abstract::AbstractTensor>(abs);
  }
  return abs;
}
MIND_API_OPERATOR_NAME_IMPL(PoolAndTile, kNamePoolAndTile, BaseOperator);
REGISTER_PRIMITIVE_C(kNamePoolAndTile, PoolAndTile);
}  // namespace ops
}  // namespace mindspore
