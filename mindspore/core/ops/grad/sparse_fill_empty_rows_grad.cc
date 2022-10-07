#include "ops/grad/sparse_fill_empty_rows_grad.h"

#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"
#include <set>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <stdio.h>

namespace mindspore {
namespace ops {
namespace {
//   void CheckSparseFillEmptyRowsGradInputs(const std::vector<AbstractBasePtr> &input_args, const std::string &op_name) {
//     const int64_t input_num = 2;
//     (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, input_num, op_name); 
//     auto reverse_index_map = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 0);
//     auto grad_values = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 1);
//     auto reverse_index_map_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(indices->BuildShape())[kShape];
//     auto grad_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(values->BuildShape())[kShape];
//     const int64_t size = 1;
//     (void)CheckAndConvertUtils::CheckInteger("indices rank", SizeToLong(reverse_index_map_shape.size()), kEqual, size, op_name);
//     (void)CheckAndConvertUtils::CheckInteger("values rank", SizeToLong(grad_values_shape.size()), kEqual, size, op_name);
//   }

abstract::TupleShapePtr SparseFillEmptyRowsGradInferShape(const PrimitivePtr &primitive,
                                                const std::vector<AbstractBasePtr> &input_args) {
    MS_EXCEPTION_IF_NULL(primitive);
    auto op_name = primitive->name();
    const int64_t input_num = 2;
    (void)CheckAndConvertUtils::CheckInteger("input numbers", SizeToLong(input_args.size()), kEqual, input_num, op_name); 

    auto reverse_index_map = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 0);
    auto grad_values = CheckAndConvertUtils::CheckArgs<abstract::AbstractTensor>(op_name, input_args, 1);

    auto reverse_index_map_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(reverse_index_map->BuildShape())[kShape];
    auto grad_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(grad_values->BuildShape())[kShape];

    const int64_t size = 1;
    
    (void)CheckAndConvertUtils::CheckInteger("indices rank", SizeToLong(reverse_index_map_shape.size()), kEqual, size, op_name);
    (void)CheckAndConvertUtils::CheckInteger("values rank", SizeToLong(grad_values_shape.size()), kEqual, size, op_name);

    abstract::ShapePtr y_values_shape;
    abstract::ShapePtr y_default_value_shape;

    ShapeVector out_y_values_shape_shape = {reverse_index_map_shape[0]};
    ShapeVector out_y_default_value_shape = {};

    y_values_shape = std::make_shared<abstract::Shape>(out_y_values_shape_shape);
    y_default_value_shape = std::make_shared<abstract::Shape>(out_y_default_value_shape);
    return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{y_values_shape, y_default_value_shape});                                    
}

TypePtr SparseFillEmptyRowsGradInferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args){
    auto op_name = primitive->name();
    const std::set<TypePtr> common_valid_types_with_bool_and_complex = {kInt8,   kInt16,  kInt32,   kInt64,   kUInt8,   kUInt16,
                                                                        kUInt32, kUInt64, kFloat16, kFloat32, kFloat64, kBool,
                                                                        kComplex64, kComplex128};
    (void)CheckAndConvertUtils::CheckTensorTypeValid("reverse_index_map", input_args[0]->BuildType(), {kInt64},
                                                   op_name);
    (void)CheckAndConvertUtils::CheckTensorTypeValid("grad_values", input_args[1]->BuildType(), common_valid_types_with_bool_and_complex,
                                                   op_name);
    return std::make_shared<Tuple>(std::vector<TypePtr>{input_args[1]->BuildType(), input_args[1]->BuildType()});
}
}

MIND_API_OPERATOR_IMPL(SparseFillEmptyRowsGrad, BaseOperator);
AbstractBasePtr SparseFillEmptyRowsGradInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                             const std::vector<abstract::AbstractBasePtr> &input_args){
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputNum = 2;  
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputNum, primitive->name());  
  auto infer_type = SparseFillEmptyRowsGradInferType(primitive, input_args);
  auto infer_shape = SparseFillEmptyRowsGradInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);                                     
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseFillEmptyRowsGrad, prim::kPrimSparseFillEmptyRowsGrad, SparseFillEmptyRowsGradInfer, nullptr, true);


}
}

