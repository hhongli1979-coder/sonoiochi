/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "ops/is_close.h"
#include <string>
#include <algorithm>
#include <memory>
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore{
namespace ops{
    namespace{
        abstract::ShapePtr IsCloseInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
            MS_EXCEPTION_IF_NULL(primitive);
            auto op_name = primitive->name();
            CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 2, op_name);
            for (const auto &item : input_args) {
                MS_EXCEPTION_IF_NULL(item);
            }
            return BroadCastInferShape(op_name, input_args);
        }
        TypePtr IsCloseInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
            MS_EXCEPTION_IF_NULL(prim);
            auto op_name = prim->name();
            CheckAndConvertUtils::CheckInteger("input number", input_args.size(), kEqual, 2, op_name);
            for (const auto &item : input_args) {
                MS_EXCEPTION_IF_NULL(item);
            }
            if (std::any_of(input_args.begin(), input_args.end(), [](const AbstractBasePtr &a) { return a == nullptr; })) {
                MS_LOG(EXCEPTION) << "nullptr";
            }
            const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt32};
            std::map<std::string, TypePtr> types;
            types.emplace("x1", input_args[0]->BuildType());
            types.emplace("x2", input_args[1]->BuildType());
            return CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, op_name);
        }
    }  //namespace
    AbstractBasePtr IsCloseInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                           const std::vector<AbstractBasePtr> &input_args) {
        (void)IsCloseInferType(primitive, input_args);
        return abstract::MakeAbstract(IsCloseInferShape(primitive, input_args), kBool);
    }
    REGISTER_PRIMITIVE_EVAL_IMPL(IsClose, prim::kPrimIsClose, IsCloseInfer, nullptr, true); 
}  //namespace ops  
}  //namespace mindspore