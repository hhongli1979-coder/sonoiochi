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

#include "ops/mode.h"
#include <map>
#include <set>
#include <string>
#include "abstract/ops/primitive_infer_map.h"
#include "ops/op_utils.h"
#include "ops/op_name.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"
namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr ModeInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto dims = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
  auto dim = GetValue<int64_t>(primitive->GetAttr("dim"));
  auto keepdim = GetValue<bool>(primitive->GetAttr("keepdim"));
  size_t dim_num = dims.size();
  if (dim < 0) dim += dim_num;
  if (dim < 0 || dim >= (int64_t)dim_num)
    MS_EXCEPTION(ValueError) << "Input attr dim must >= " << -1 * (int64_t)dim_num << " and < " << dim_num;
  std::vector<int64_t> values_shape = dims;
  values_shape.erase(values_shape.begin() + dim);
  if (keepdim == true) values_shape.insert(values_shape.begin() + dim, 1);
  auto values_shape_out = std::make_shared<abstract::Shape>(values_shape);
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{values_shape_out, values_shape_out});
}

TuplePtr ModeInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kInt8, kInt16, kInt32, kInt64, kUInt8};
  auto value_type = CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, op_name);
  return std::make_shared<Tuple>(std::vector<TypePtr>{value_type, kInt64});
}
}  //namespace


void Mode::set_dim(const int dim) { (void)this->AddAttr(kDim, api::MakeValue(dim)); }

int Mode::get_dim() const { return GetValue<int64_t>(GetAttr(kDim)); }

void Mode::set_keepdim(const bool keepdim) { (void)this->AddAttr(kKeepdim, api::MakeValue(keepdim)); }

bool Mode::get_keepdim() const { return GetValue<bool>(GetAttr(kKeepdim)); }

void Mode::Init(const int dim = -1,const bool keepdim = true){ set_dim(dim);set_keepdim(keepdim); }
AbstractBasePtr ModeInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                          const std::vector<AbstractBasePtr> &input_args) {
    MS_EXCEPTION_IF_NULL(primitive);
    auto types =  ModeInferType(primitive, input_args);
    auto shapes = ModeInferShape(primitive, input_args);
    return abstract::MakeAbstract(shapes, types);
}

MIND_API_OPERATOR_IMPL(Mode, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(Mode, prim::kPrimMode, ModeInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore