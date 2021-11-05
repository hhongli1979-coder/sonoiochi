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

#include <string>
#include <algorithm>
#include <memory>
#include <map>
#include <set>
#include <vector>
#include "ops/matrix_diag_v3.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr MatrixDiagV3InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {

  MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name=primitive->name();

   const int64_t input_num = 5;
    // 校验输入个数>=5
    CheckAndConvertUtils::CheckInputArgs("input numbers",SizeToLong(input_args.size()), kGreaterEqual, input_num, prim_name);
    for(const auto &item : input_args)
    {
     MS_EXCEPTION_IF_NULL(item);
    }

    CheckAndConvertUtils::CheckInteger("diagonal rank",SizeToLong(input_args[]), kGreaterEqual, input_num, prim_name);




return std::make_shared<abstract::Shape>();

}

TypePtr MatrixDiagV3InferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {

MS_EXCEPTION_IF_NULL(primitive);
  auto prim_name=prim->name();

   const int64_t input_num = 5;
    // 校验输入个数>=5
    CheckAndConvertUtils::CheckInputArgs("input numbers",SizeToLong(input_args.size()), kGreaterEqual, input_num, prim_name);
    for(const auto &item : input_args)
    {
     MS_EXCEPTION_IF_NULL(item);
    }

    auto dia_type=CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,0);
    auto pad_type=CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(prim_name,input_args,4);
    (void)abstract::CheckAndConvertUtils::CheckTypeSame(prim_name,dia_type,pad_type);


return std::make_shared<Tuple>(std::vector<TypePtr>{type, type});
}

}  // namespace



AbstractBasePtr MatrixDiagV3Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                         const std::vector<AbstractBasePtr> &input_args) {

    auto infer_type = MatrixDiagV3InferType(primitive, input_args);
    auto infer_shape = MatrixDiagV3InferShape(primitive, input_args);
    return abstract::MakeAbstract(infer_shape, infer_type);

  }
REGISTER_PRIMITIVE_EVAL_IMPL(MatrixDiagV3, prim::kPrimMatrixDiagV3,MatrixDiagV3Infer,nullptr,true);
}  // namespace ops
}  // namespace mindspore
