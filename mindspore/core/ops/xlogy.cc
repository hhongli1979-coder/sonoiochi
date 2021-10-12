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

#include <functional>
#include "ops/xlogy.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"
#include "ops/op_utils.h"


namespace mindspore {
namespace ops {

//匿名空间内定义算子推理需调用的函数
namespace{
    //匿名空间内定义算子输出Shape推理函数
    abstract::ShapePtr XlogyInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args)
    {
        MS_EXCEPTION_IF_NULL(primitive);
        auto prim_name = primitive->name();
        const int64_t input_num = 2;
        (void)CheckAndConverUtils::CheckInteger("input number", SizeToLong(input_args.size()), kEqual, input_num, prim_name);
        for(const auto &item : input_args)
        {
            MS_EXCEPTION_IF_NULL(item);
        }
        auto x = CheckAndConverUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
        auto y = CheckAndConverUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1);
        (void)abstract::CheckShapeSame(prim_name, x, y);
        auto z = input_args[0]->BuildShape();
        MS_EXCEPTION_IF_NULL(z);
        auto shape_element = z->cast<abstract::ShapePtr>();
        MS_EXCEPTION_IF_NULL(shape_element);
        return shape_element;
    }

    //匿名空间内定义算子输出Type推理函数
    TypePtr XlogyInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args)
    {
         MS_EXCEPTION_IF_NULL(prim);
        auto prim_name = prim->name();
        const int64_t input_num = 2;
        (void)CheckAndConverUtils::CheckInteger("input number",SizeToLong(input_args.size()), kEqual, input_num, prim_name);
        MS_EXCEPTION_IF_NULL(input_args[0]);
        auto x = CheckAndConverUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 0);
        auto y = CheckAndConverUtils::CheckArgs<abstract::AbstractTensor>(prim_name, input_args, 1)
        (void)abstract::CheckDtypeSame(prim_name, x, y);
        auto z_type = input_args[0]->BuildType();
        MS_EXCEPTION_IF_NULL(z_type);
        if(!z_type->isa<TensorType>())
        {
            MS_EXCEPTION_IF_NULL<< "The "<< prim_name << "'s"<< " input must be tensor type but got "<< z_type->ToString();
        }
        const std::set<TypePtr> valid_types = {kHalf, kFloat32, kFloat64, kComplex64, kComplex128};
        (void)CheckAndConverUtils::CheckTensorTypeValid("x", z_type, valid_types, op_name);
        return z_type;
    }
}

AbstractBasePtr XlogyInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args)
{
    auto shape = XlogyInferShape(primitive, input_args);
    auto type =  XlogyInferType(primitive, input_args);
    return abstract::MakeAbstract(shape, type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Xlogy, prim::kPrimXlogy, XlogyInfer,nullptr, true);
}  // namespace ops
}  // namespace mindspore
