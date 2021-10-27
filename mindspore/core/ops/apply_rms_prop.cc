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

#include <map>
#include <memory>
#include <vector>
#include <string>

#include "ops/apply_rms_prop.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
namespace mindspore{
    namespace ops{
        namespace {
        abstract::TupleShapePtr InferShape(const PrimitivePtr &primitive, const
            std::vector<AbstractBasePtr> &input_args) {
                // def infer_shape(self, var_shape, mean_square_shape, moment_shape, learning_rate_shape, grad_shape, decay_shape,
                //     momentum_shape, epsilon_shape):
                //     validator.check("var_shape", var_shape, "mean_square_shape", mean_square_shape, Rel.EQ, self.name)
                //     validator.check("var_shape", var_shape, "moment_shape", moment_shape, Rel.EQ, self.name)
                //     validator.check("var_shape", var_shape, "grad_shape", grad_shape, Rel.EQ, self.name)
                //     return var_shape
            auto prim_name = primitive->name();
//            const int64_t inputnum = 8;
            auto var_shape_ptr = input_args[0]->BuildShape();
            auto mean_square_shape_ptr = input_args[1]->BuildShape();
            auto moment_shape_ptr = input_args[2]->BuildShape();

            auto var_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(var_shape_ptr)[kShape];
            auto mean_square_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(mean_square_shape_ptr)[kShape];
            auto moment_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(moment_shape_ptr)[kShape];
            auto grad_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[4]->BuildShape())[kShape];
            auto lr_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];


            std::map<std::string, ShapeVector> same_shape_args_map;
            (void)same_shape_args_map.insert({"shape of ms ", mean_square_shape_map});
            (void)same_shape_args_map.insert({"shape of mom ", moment_shape_map});
            (void)same_shape_args_map.insert({"shape of grad ", grad_shape_map});
            for (auto &elem : same_shape_args_map) {
                CheckAndConvertUtils::Check(elem.first, elem.second, kEqual, "var shape", var_shape_map, prim_name);
            }



            // auto len = var_shape.size()
            // if(len != mean_square_shape.size() || len != moment_shape.size() || len != grad_shape.size()){
            //     MS_LOG(NoExceptionType) << "var_shape or mean_square_shape or moment_shape or grad_shape is not equal";
            // }

            // CheckAndConvertUtils::Check("var_shapemap",var_shape,
            //      kEqual, "mean_square_shapemap", mean_square_shape, prim_name); 
            // CheckAndConvertUtils::Check("var_shapemap",var_shapemap,
            //      kEqual, "moment_shapemap", moment_shape, prim_name); 
            // CheckAndConvertUtils::Check("var_shapemap",var_shapemap,
            //      kEqual, "grad_shapemap", grad_shape, prim_name); 
            //校验入参是否为5
            // input_args[0]->BuildShape()
            // //判断grad 和 var 以及 accmu是否一致
            // auto var_shapemap = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape())[kShape];
            // //指向Shape的指针列表
            // auto accum_shapemap = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->BuildShape())[kShape];
            // auto grad_shapemap = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[3]->BuildShape())[kShape];
            // const int64_t dim_var = SizeToLong(var_shapemap.size())
            // CheckAndConvertUtils::CheckInteger("dim_var", SizeToLong(accum_shapemap.size()), kEqual, dim_var, op_name);
            // CheckAndConvertUtils::CheckInteger("dim_var", SizeToLong(grad_shapemap.size()), kEqual, dim_var, op_name);

            // CheckAndConvertUtils::GetValue()
            // auto inshape = var_shapemap[kShape];
            // //输入和输出Shape一样
            // auto output = inshape;
            return std::make_shared<abstract::TupleShape>(
                std::vector<abstract::BaseShapePtr>{var_shape_ptr, mean_square_shape_ptr, moment_shape_ptr});

        }
        Tuple InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
            auto prim_name = prim->name();
            (void)CheckAndConvertUtils::CheckInteger("input number", SizeToLong(input_args.size()), kGreaterEqual, 6, prim_name);
            for (const auto &item : input_args) {
                MS_EXCEPTION_IF_NULL(item);
            }
            auto var_type = input_args[0]->BuildType();
            auto ms_type = input_args[1]->BuildType();
            auto mom_type = input_args[2]->BuildType();
            auto lr_type = input_args[3]->BuildType();
            auto grad_type = input_args[4]->BuildType();
            // auto rho_type = input_args[5]->BuildType();
            // auto momentum_type = input_args[6]->BuildType();
            // auto epsilon_type = input_args[7]->BuildType();


            
            const std::set<TypePtr> valid_types = {kInt8,kInt16,kInt32,kInt64,kUInt8,
                kUInt16,kUInt32,kUInt64,kFloat16,kFloat32,kFloat64,kComplex64,kComplex128};
            // Args ms、mom、grad must have the same type as var
            std::map<std::string, TypePtr> args;
            (void)args.insert({"var", var_type});
            (void)args.insert({"ms", ms_type});
            (void)args.insert({"mom", mom_type});
            (void)args.insert({"grad", grad_type});
            (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);
             // Args lr must be a scalar type
               const std::set<TypePtr> valid_types1 = {kFloat16, kFloat32};
            // std::map<std::string, TypePtr> args2;
            // (void)args2.insert({"rho", rho_type},{"epsilon",epsilon_type},{"momentum",momentum_type});
            // (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args2, valid_types1, prim_name);
            // Check indices type
            std::map<std::string, TypePtr> args3;
            (void)args3.insert({"lr", lr_type});
            (void)CheckAndConvertUtils::CheckScalarOrTensorTypesSame(args3, valid_types1, prim_name);

            return Tuple(std::vector<TypePtr>{var_type, ms_type, mom_type});
        }
        
        ValuePtr inferValue(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args){
            // MS_EXCEPTION_IF_NULL(input_args[5]);
            // MS_EXCEPTION_IF_NULL(input_args[6]);
            // MS_EXCEPTION_IF_NULL(input_args[7]);
            return nullptr;
        }

        AbstractBasePtr ApplyRMSPropInfer(const abstract::AnalysisEnginePtr &, const
            PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
                auto typelist = InferType(primitive,input_args);
                auto shapelist = InferShape(primitive, input_args)->shape();
                inferValue(primitive,input_args);
                auto x1 = std::make_shared<abstract::AbstractTensor>(typelist[0],shapelist[0]);
                auto x2 = std::make_shared<abstract::AbstractTensor>(typelist[1],shapelist[1]);
                auto x3 = std::make_shared<abstract::AbstractTensor>(typelist[2],shapelist[2]);
                std::vector<AbstractBasePtr> v;
                v.emplace_back(x1);
                v.emplace_back(x2);
                v.emplace_back(x3);
                return std::make_shared<abstract::AbstractTuple>(v);
        }

        REGISTER_PRIMITIVE_EVAL_IMPL(ApplyRMSProp,prim::kPrimApplyRMSProp,ApplyRMSPropInfer,nullptr,true);

    }

}
}