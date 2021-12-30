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

#include "ops/dynamic_batch_to_space.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops{
namespace {
abstract::ShapePtr DynamicBatchToSpaceInferShape(const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto x_min_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kMinShape];
  auto x_max_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kMaxShape];
  auto x_shape_ptr = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  const int64_t x_rank = 4;
  (void)CheckAndConvertUtils::CheckInteger("x rank", SizeToLong(x_shape.size()), kEqual, x_rank, prim_name);
  auto block_size = GetValue<int64_t>(primitive->GetAttr(kBlockSize));
  // check crops
  auto crops_value = input_args[kInputIndex1]->BuildValue();
  if (crops_value == nullptr) {
    return nullptr;
  }
  auto crops = CheckAndConvertUtils::CheckTensorIntValue("crops_value", crops_value, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("crops's subtraction lists", crops.size(), kEqual, 4, prim_name);
  for (size_t i = 0; i < crops.size(); ++i) {
    CheckAndConvertUtils::CheckInteger("crops's element", crops[i], kGreaterEqual, 0, prim_name);
  }
  auto out_shape = x_shape;
  auto out_min_shape = x_min_shape;
  auto out_max_shape = x_max_shape;
  for (size_t i = 0; i < 2; ++i) {
    auto x_block_prod = out_shape[i + 2] * block_size;
    auto x_block_prod_min = out_min_shape[i + 2] * block_size;
    auto x_block_prod_max = out_max_shape[i + 2] * block_size;
    auto crops_sum = crops[i * 2 + 0] + crops[i * 2 + 1];
    CheckAndConvertUtils::Check("x block shape prod", x_block_prod, kGreaterThan, "crops sum", crops_sum, prim_name);
    CheckAndConvertUtils::Check("x block shape prod min", x_block_prod_min, kGreaterThan, "crops sum", crops_sum,
                                prim_name);
    CheckAndConvertUtils::Check("x block shape prod max", x_block_prod_max, kGreaterThan, "crops sum", crops_sum,
                                prim_name);
    out_shape[i + 2] = x_block_prod - crops_sum;
    out_min_shape[i + 2] = x_block_prod_min - crops_sum;
    out_max_shape[i + 2] = x_block_prod_max - crops_sum;
  }
  auto block_size_prod = block_size * block_size;
  if (!x_shape_ptr->IsDynamic()) {
    if ((out_shape[0] % block_size_prod) !=0 ) {
      MS_EXCEPTION(ValueError) << "For "<< prim_name <<", the shape of output with index 0 must be divided exactly "
                               << "by block_size_prod, but got the shape of output: " << out_shape
                               << " and block_size_prod: " << block_size_prod << ".";

    }
//    if ((out_min_shape[0] % block_size_prod) !=0 ) {
//      MS_EXCEPTION(ValueError) << "For "<< prim_name <<", the min shape of output with index 0 must be divided exactly "
//                               << "by block_size_prod, but got the shape of output: " << out_min_shape
//                               << " and block_size_prod: " << block_size_prod << ".";
//
//    }
    if ((out_max_shape[0] % block_size_prod) !=0 ) {
      MS_EXCEPTION(ValueError) << "For "<< prim_name <<", the max shape of output with index 0 must be divided exactly "
                               << "by block_size_prod, but got the shape of output: " << out_max_shape
                               << " and block_size_prod: " << block_size_prod << ".";

    }
  }
  out_shape[0] /= block_size_prod;
  out_min_shape[0] /= block_size_prod;
  out_max_shape[0] /= block_size_prod;
  return std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape);
}

TypePtr DynamicBatchToSpaceInferType(const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
//  auto crops_type = input_args[kInputIndex1]->BuildType();
//  const std::set<TypePtr> valid_types = {kList, kTuple};
//  (void)CheckAndConvertUtils::CheckTypeValid("crops type", crops_type, valid_types, prim_name);
  return CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[kInputIndex0]->BuildType(),
                                                    common_valid_types, prim_name);
}
}  // namespace

void DynamicBatchToSpace::Init(const int64_t &block_size) {
  this->set_block_size(block_size);
}

void DynamicBatchToSpace::set_block_size(const int64_t &block_size) {
  (void)this->AddAttr(kBlockSize, MakeValue(block_size));
}

int64_t DynamicBatchToSpace::get_block_size() const {
  auto value_ptr = this->GetAttr(kBlockSize);
  return GetValue<int64_t>(value_ptr);
}

AbstractBasePtr DynamicBatchToSpaceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                         const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name = primitive->name();
  const int64_t kInputNum = 2;
  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, kInputNum, prim_name);
  for (const auto &item : input_args) {
    MS_EXCEPTION_IF_NULL(item);
  }
  auto infer_type = DynamicBatchToSpaceInferType(primitive, input_args);
  auto infer_shape = DynamicBatchToSpaceInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(DynamicBatchToSpace, prim::kPrimDynamicBatchToSpace, DynamicBatchToSpaceInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore