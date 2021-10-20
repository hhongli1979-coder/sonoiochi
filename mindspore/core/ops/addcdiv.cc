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

#include "ops/addcdiv.h"
#include <algorithm>
#include <set>
#include <map>
#include <string>
#include <memory>
#include <vector>
#include <iostream>
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"


namespace mindspore {
    namespace ops {
        namespace {
            abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
                MS_EXCEPTION_IF_NULL(primitive);
                auto prim_name = primitive->name();
                const int64_t input_num = 4;
<<<<<<< HEAD
=======
                std::cout<<"SizeToLong(input_args.size()):"<<SizeToLong(input_args.size());
>>>>>>> 9c77929ffcb2551bc61898b4ba2b9efa524ca308
                (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
                for (const auto &item : input_args) {
                    MS_EXCEPTION_IF_NULL(item);
                }
                auto output_shape = BroadCastInferShape(prim_name, input_args);
                MS_EXCEPTION_IF_NULL(output_shape);
                return output_shape;
            }

            TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
                MS_EXCEPTION_IF_NULL(primitive);
                auto prim_name = primitive->name();
                std::map<std::string, TypePtr> types;
                (void)types.emplace("input_data", input_args[0]->BuildType());
                (void)types.emplace("input_x", input_args[1]->BuildType());
                (void)types.emplace("input_y", input_args[2]->BuildType());
                const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt32, kInt64};
                auto output_type = CheckAndConvertUtils::CheckTensorTypeSame(types, valid_types, prim_name);
                return output_type;
            }
        }  // namespace
        AbstractBasePtr AddcdivInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
            MS_EXCEPTION_IF_NULL(primitive);

            return abstract::MakeAbstract(InferShape(primitive, input_args), InferType(primitive, input_args));
        }
        REGISTER_PRIMITIVE_EVAL_IMPL(Addcdiv, prim::kPrimAddcdiv, AddcdivInfer, nullptr, true);
    }  // namespace ops
<<<<<<< HEAD
}  // namespace mindspore
=======
}  // namespace mindspore
>>>>>>> 9c77929ffcb2551bc61898b4ba2b9efa524ca308
