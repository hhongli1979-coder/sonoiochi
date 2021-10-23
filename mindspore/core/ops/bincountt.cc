#include <vector>
#include <map>
#include <set>
#include <string>

#include "ops/bincountt.h"
#include "utils/check_convert_utils.h"
#include "abstract/primitive_infer_map.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  std::cout<<"here1";
  auto size_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[1]->GetShapeTrack())[kShape];
  CheckAndConvertUtils::CheckInteger("size", size_shape.size(), kEqual, 0, primitive->name());
  int64_t size_val = 1;
  std::cout<<"here2";
  if(input_args[1]->isa<abstract::AbstractTensor>()){
    //input_args[0] is a AbstractBase
    std::cout<<"here";
    auto size = input_args[1]->cast<abstract::AbstractTensorPtr>();
    MS_EXCEPTION_IF_NULL(size);
    auto size_value_ptr = size->BuildValue();
    MS_EXCEPTION_IF_NULL(size_value_ptr);
    size_val = GetValue<int64_t>(size_value_ptr);
    // auto size_tensor=size_value_ptr->cast<tensor::TensorPtr>();
    // std::cout<<size_tensor->data_c();
  } else if (input_args[1]->isa<abstract::AbstractScalar>()) {
    std::cout<<"here??";
    auto size = input_args[1]->cast<abstract::AbstractScalarPtr>();
    size_val = GetValue<int64_t>(size->BuildValue());
    std::cout<<"size val"<<size_val;
  }
  std::cout<<"here???";
  auto size_tensor = input_args[0]->BuildValue()->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(size_tensor);

  const std::set<TypePtr> valid_types = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("size", input_args[1]->BuildType(), valid_types, primitive->name());
  CheckAndConvertUtils::CheckInteger("size value", size_val, kGreaterEqual, 0, primitive->name());

  std::vector<int64_t> out_shape;
  (void)out_shape.emplace_back(1);
  (void)out_shape.emplace_back(size_val);
  auto return_shape = out_shape;
  return std::make_shared<abstract::Shape>(return_shape);
}
TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  std::cout<<"here infer type";
  MS_EXCEPTION_IF_NULL(primitive);
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kInt32, kInt64};
  if(input_args.size()==0){
    TypePtr weights_empty_type=kFloat32;
    return weights_empty_type;
  }else{
    return CheckAndConvertUtils::CheckTensorTypeValid("weights", input_args[2]->BuildType(), valid_types,
                                                    primitive->name());
  }
}
}  // namespace

AbstractBasePtr BincounttInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                             const std::vector<AbstractBasePtr> &input_args) {
  std::cout<<"here infer?";
  const int64_t input_num = 3;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  const std::set<TypePtr> valid_types = {kInt32};
  CheckAndConvertUtils::CheckTensorTypeValid("array", input_args[0]->BuildType(), valid_types,
                                                    primitive->name());
  return std::make_shared<abstract::AbstractTensor>(InferType(primitive, input_args),
                                                    InferShape(primitive, input_args)->shape());
}

REGISTER_PRIMITIVE_EVAL_IMPL(Bincountt, prim::kPrimBincountt, BincounttInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore
