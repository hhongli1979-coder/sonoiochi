
#include "ops/sparse_to_sparse_set_operation.h"
#include <set>
#include <vector>
#include <algorithm>

#include "ops/op_utils.h"
#include "utils/tensor_construct_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr SparseToSparseSetOperationInferShape(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = primitive->name();
  MS_EXCEPTION_IF_NULL(primitive);
  auto x1_indices_shape_ptr = input_args[0]->BuildShape();
  auto x1_values_shape_ptr = input_args[1]->BuildShape();
  auto x1_shape_shape_ptr = input_args[2]->BuildShape();
  auto x2_indices_shape_ptr = input_args[3]->BuildShape();
  auto x2_values_shape_ptr = input_args[4]->BuildShape();
  auto x2_shape_shape_ptr = input_args[5]->BuildShape();

  auto x1_indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x1_indices_shape_ptr)[kShape];
  auto x1_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x1_values_shape_ptr)[kShape];
  auto x1_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x1_shape_shape_ptr)[kShape];
  auto x2_indices_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2_indices_shape_ptr)[kShape];
  auto x2_values_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2_values_shape_ptr)[kShape];
  auto x2_shape_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(x2_shape_shape_ptr)[kShape];
  
  // Args x2_indice must be 2D tensor, x2_values and x2_shape must be 1D tensor
  const int64_t tensor2d_num = 2;
  const int64_t tensor1d_num = 1;
  (void)CheckAndConvertUtils::CheckInteger("dimension of x1_indices", x1_indices_shape.size(), kEqual, tensor2d_num, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dimension of x1_values", x1_values_shape.size(), kEqual, tensor1d_num, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dimension of x1_shape", x1_shape_shape.size(), kEqual, tensor1d_num, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dimension of x2_indices", x2_indices_shape.size(), kEqual, tensor2d_num, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dimension of x2_values", x2_values_shape.size(), kEqual, tensor1d_num, prim_name);
  (void)CheckAndConvertUtils::CheckInteger("dimension of x2_shape", x2_shape_shape.size(), kEqual, tensor1d_num, prim_name);

  // Dimension of x1 must be equal or greater than 2
  // x2_value shape must be equal to the first dimension of x2_indices
  CheckAndConvertUtils::Check("x2_values shape", x2_values_shape[0], kEqual, x2_indices_shape[0], prim_name);
  std::string set_operation_str = GetValue<std::string>(primitive->GetAttr("set_operation"));
  std::transform(set_operation_str.begin(), set_operation_str.end(), set_operation_str.begin(), ::tolower);
  int64_t x1_size = SizeToLong(x1_values_shape[0]);
  int64_t x2_size = SizeToLong(x2_values_shape[0]);

  //y__size_min and y__size_max infer
  int64_t y_size_min = 0;
  int64_t y_size_max = 0;

  if ("a-b" == set_operation_str) {
    y_size_max = x1_size;
  } else if ("b-a" == set_operation_str) {
    y_size_max = x2_size;
  } else if ("intersection" == set_operation_str) {
    y_size_max = std::max(x1_size, x2_size);
  } else if ("union" == set_operation_str) {
    y_size_max = x1_size + x2_size;
  } else {
        MS_EXCEPTION(ValueError)
        << "For " << prim_name
        << ", the attr set_operation must be one of 'a-b', 'b-a', 'intersection', 'union', but get"  
        << set_operation_str << ".";
  }


  //y_indices shape infer
  ShapeVector y_indices_shape = {-1, SizeToLong(x1_indices_shape.size())};
  ShapeVector y_indices_min_shape = { y_size_min, SizeToLong(x1_indices_shape.size())};
  ShapeVector y_indices_max_shape = { y_size_max, SizeToLong(x1_indices_shape.size())};
  abstract::BaseShapePtr y_indices_shape_ptr = std::make_shared<abstract::Shape>(y_indices_shape, y_indices_min_shape, y_indices_max_shape);
  
  //y_values shape infer
  ShapeVector y_values_shape = {-1};
  ShapeVector y_values_min_shape = {y_size_min};
  ShapeVector y_values_max_shape = {y_size_max};
  abstract::BaseShapePtr y_values_shape_ptr = std::make_shared<abstract::Shape>(y_values_shape, y_values_min_shape, y_values_max_shape);

  //y_shape shape infer
  ShapeVector y_shape_shape = {SizeToLong(x1_shape_shape.size())};
  ShapeVector y_shape_min_shape = {SizeToLong(x1_shape_shape.size())};
  ShapeVector y_shape_max_shape = {SizeToLong(x1_shape_shape.size())};
  abstract::BaseShapePtr y_shape_shape_ptr = std::make_shared<abstract::Shape>(y_shape_shape, y_shape_min_shape, y_shape_max_shape);
  
  return std::make_shared<abstract::TupleShape>(
    std::vector<abstract::BaseShapePtr>{y_indices_shape_ptr, y_values_shape_ptr, y_shape_shape_ptr});
}

TuplePtr SparseToSparseSetOperationInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  auto prim_name = prim->name();
  auto x1_indices_type = input_args[0]->BuildType();
  auto x1_values_type = input_args[1]->BuildType();
  auto x1_shape_type = input_args[2]->BuildType();
  auto x2_indices_type = input_args[3]->BuildType();
  auto x2_values_type = input_args[4]->BuildType();
  auto x2_shape_type = input_args[5]->BuildType();

  const std::set<TypePtr> valid_types = {kInt8, kInt16, kInt32, kInt64, kUInt8, kUInt16, kString};

  // Args x2_values must have the same type as x1
  std::map<std::string, TypePtr> args;
  (void)args.insert({"x1_values", x1_values_type});
  (void)args.insert({"x2_values", x2_values_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args, valid_types, prim_name);

  const std::set<TypePtr> valid_types1 = {kInt64};
  // Args x1_indices,x2_shape,x2_indices,x2_shape  type int64
  std::map<std::string, TypePtr> args1;
  (void)args1.insert({"x1_indices", x2_indices_type});
  (void)args1.insert({"x1_shape", x2_shape_type});
  (void)args1.insert({"x2_indices", x2_indices_type});
  (void)args1.insert({"x2_shape", x2_shape_type});
  (void)CheckAndConvertUtils::CheckTensorTypeSame(args1, valid_types1, prim_name);

  return std::make_shared<Tuple>(std::vector<TypePtr>{kInt64, x1_values_type, kInt64});
}
}  // namespace

MIND_API_OPERATOR_IMPL(SparseToSparseSetOperation, BaseOperator);
std::string SparseToSparseSetOperation::get_operation() const {
  auto value_ptr = GetAttr("set_operation");
  return GetValue<std::string>(value_ptr);
}
AbstractBasePtr SparseToSparseSetOperationInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 6;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  return abstract::MakeAbstract(SparseToSparseSetOperationInferShape(primitive, input_args),
                                SparseToSparseSetOperationInferType(primitive, input_args));
}
REGISTER_PRIMITIVE_EVAL_IMPL(SparseToSparseSetOperation, prim::kPrimSparseToSparseSetOperation,
                             SparseToSparseSetOperationInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore