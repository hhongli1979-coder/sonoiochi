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
#include "ops/batch_to_space.h"
#include <math.h>

#include <algorithm>
#include <set>

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr BatchToSpaceInferShape(const PrimitivePtr &primitive,
                                          const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  auto x_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  auto x_min_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kMinShape];
  auto x_max_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kMaxShape];
  // auto x_shape_ptr = input_args[kInputIndex0]->BuildShape()->cast<abstract::ShapePtr>();
  const int64_t x_rank = 4;
  (void)CheckAndConvertUtils::CheckInteger("x rank", SizeToLong(x_shape.size()), kEqual, x_rank, prim_name);
  auto block_size = GetValue<int64_t>(primitive->GetAttr("block_size"));
  // // check crops
  // auto crops_value = input_args[kInputIndex1]->BuildValue();
  // if (crops_value == nullptr) {
  //   return nullptr;
  // }
  // auto crops = CheckAndConvertUtils::CheckTensorIntValue("crops_value", crops_value, prim_name);
  // (void)CheckAndConvertUtils::CheckInteger("crops's subtraction lists", crops.size(), kEqual, 4, prim_name);
  // for (size_t i = 0; i < crops.size(); ++i) {
  //   CheckAndConvertUtils::CheckInteger("crops's element", crops[i], kGreaterEqual, 0, prim_name);
  // }

  auto out_shape = x_shape;
  auto out_min_shape = x_min_shape;
  auto out_max_shape = x_max_shape;

  // CheckAndConvertUtils::CheckMinMaxShape(x_shape, &x_min_shape, &x_max_shape);
  std::vector<int64_t> crops={1,2,1,2};
  // std::vector<int64_t> crops;

  // auto crops_value = input_args[kInputIndex1]->BuildValue();
  // MS_EXCEPTION_IF_NULL(crops_value);
  // if (crops_value->isa<tensor::Tensor>()) {
  //   std::cout << "crops_value->isa<tensor::Tensor>()" << std::endl;
  //   crops = CheckAndConvertUtils::CheckTensorIntValue("crops", crops_value, prim_name);
  // } else {
  //   std::cout << "crops_value->cast<ValueListPtr>()->value();" << std::endl;
  //   std::vector<ValuePtr> attr_vec = crops_value->cast<ValueListPtr>()->value();
  //   auto d0 = CheckAndConvertUtils::CheckListInt("crops[0]", attr_vec[0], prim_name);
  //   auto d1 = CheckAndConvertUtils::CheckListInt("crops[1]", attr_vec[1], prim_name);
  //   crops = std::vector<int64_t>{d0[0],d0[1],d1[0],d1[1]};
  // }

  // out_min_shape = out_max_shape;

  std::cout << out_shape.size() << ' ' << out_min_shape.size() << ' ' << out_max_shape.size() << ' ' << std::endl;
  std::cout << "x_shape "
            << " " << out_shape[0] << " " << out_shape[1] << " " << out_shape[2] << " " << out_shape[3] << std::endl;
  if (out_min_shape.size())
    std::cout << "x_min_shape "
              << " " << out_min_shape[0] << " " << out_min_shape[1] << " " << out_min_shape[2] << " "
              << out_min_shape[3] << std::endl;
  if (out_max_shape.size())
    std::cout << "x_max_shape "
              << " " << out_max_shape[0] << " " << out_max_shape[1] << " " << out_max_shape[2] << " "
              << out_max_shape[3] << std::endl;

  for (size_t i = 0; i < 2; ++i) {
    auto crops_sum = crops[i * 2 + 0] + crops[i * 2 + 1];

    auto x_block_prod = out_shape[i + 2] * block_size;

    if (out_shape[i + 2] != abstract::Shape::SHP_ANY) {
      out_shape[i + 2] = x_block_prod - crops_sum;
    }
    if (out_min_shape.size()) {
      auto x_block_prod_min = out_min_shape[i + 2] * block_size;
      out_min_shape[i + 2] = x_block_prod_min - crops_sum;
      // out_min_shape[i + 2] = std::max(out_min_shape[i + 2], 1l);
    }
    if (out_max_shape.size()) {
      auto x_block_prod_max = out_max_shape[i + 2] * block_size;
      out_max_shape[i + 2] = x_block_prod_max - crops_sum;
    }
  }
  auto block_size_prod = block_size * block_size;

  if (out_shape[0] != abstract::Shape::SHP_ANY) {
    out_shape[0] /= block_size_prod;
  }
  if (out_min_shape.size()) {
    out_min_shape[0] /= block_size_prod;
    // out_min_shape[0] = std::max(out_min_shape[0], 1l);
  }

  if (out_max_shape.size()) {
    out_max_shape[0] /= block_size_prod;
  }

  std::cout << "out_shape "
            << " " << out_shape[0] << " " << out_shape[1] << " " << out_shape[2] << " " << out_shape[3] << std::endl;
  if (out_min_shape.size())
    std::cout << "out_min_shape "
              << " " << out_min_shape[0] << " " << out_min_shape[1] << " " << out_min_shape[2] << " "
              << out_min_shape[3] << std::endl;
  if (out_max_shape.size())
    std::cout << "out_max_shape "
              << " " << out_max_shape[0] << " " << out_max_shape[1] << " " << out_max_shape[2] << " "
              << out_max_shape[3] << std::endl;
  if (!out_min_shape.size())
    return std::make_shared<abstract::Shape>(out_shape);
  return std::make_shared<abstract::Shape>(out_shape, out_min_shape, out_max_shape);
}
TypePtr BatchToSpaceInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  //  auto crops_type = input_args[kInputIndex1]->BuildType();
  //  const std::set<TypePtr> valid_types = {kList, kTuple};
  //  (void)CheckAndConvertUtils::CheckTypeValid("crops type", crops_type, valid_types, prim_name);
  return CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[kInputIndex0]->BuildType(), common_valid_types,
                                                    prim_name);
}
}  // namespace

MIND_API_OPERATOR_IMPL(BatchToSpace, BaseOperator);

void BatchToSpace::Init(const int64_t &block_size) { this->set_block_size(block_size); }

void BatchToSpace::set_block_size(const int64_t &block_size) {
  //  (void)this->AddAttr("block_size", MakeValue(block_size));
  (void)this->AddAttr(kBlockSize, api::MakeValue(block_size));
}

int64_t BatchToSpace::get_block_size() const {
  auto value_ptr = this->GetAttr("block_size");
  return GetValue<int64_t>(value_ptr);
}

AbstractBasePtr BatchToSpaceInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                  const std::vector<AbstractBasePtr> &input_args) {
  //  MS_EXCEPTION_IF_NULL(primitive);
  //  auto prim_name = primitive->name();
  //  const int64_t kInputNum = 2;
  //  (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, kInputNum,
  //  prim_name); for (const auto &item : input_args) {
  //    MS_EXCEPTION_IF_NULL(item);
  //  }
  std::cout << "------------------infertype开始-------------------" << std::endl;
  auto infer_type = BatchToSpaceInferType(primitive, input_args);
  std::cout << "------------------infertype结束-------------------" << std::endl;
  auto infer_shape = BatchToSpaceInferShape(primitive, input_args);
  std::cout << "------------------infer结束-------------------" << std::endl;
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_PRIMITIVE_EVAL_IMPL(BatchToSpace, prim::kPrimBatchToSpace, BatchToSpaceInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
