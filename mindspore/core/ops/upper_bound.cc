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

#include "ops/upper_bound.h"

namespace mindspore {
  namespace ops {
    namespace {
      abstract::ShapePtr UpperBoundInferShape(const PrimitivePtr &primitive, 
                                        const std::vector<AbstractBasePtr> &input_args) {
        MS_EXCEPTION_IF_NULL(primitive);
        auto out_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
        return std::make_shared<abstract::Shape>(out_shape);
      }

      TypePtr UpperBoundInferType(const PrimitivePtr &primitive, 
                            const std::vector<AbstractBasePtr> &input_args) {
        if (std::any_of(input_args.begin(), input_args.end(), [](AbstractBasePtr arg) { return arg == nullptr; })) {
          MS_LOG(EXCEPTION) << "nullptr";
        }
        auto dtype_attr = primitive->GetAttr("out_type");
        auto out_type = dtype_attr->cast<TypePtr>();
        return out_type;
      }
    }  // namespace

    AbstractBasePtr UpperBoundInfer(const abstract::AnalysisEnginePtr &, 
                                const PrimitivePtr &primitive,
                                const std::vector<AbstractBasePtr> &input_args) {
      MS_EXCEPTION_IF_NULL(primitive);
      const int64_t input_num = 2;
      CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
      auto infer_type = UpperBoundInferType(primitive, input_args);
      auto infer_shape = UpperBoundInferShape(primitive, input_args);
      return abstract::MakeAbstract(infer_shape, infer_type);
    }

    REGISTER_PRIMITIVE_EVAL_IMPL(UpperBound, prim::kPrimUpperBound, UpperBoundInfer, nullptr, true);
  }  // namespace ops
}  // namespace mindspore
