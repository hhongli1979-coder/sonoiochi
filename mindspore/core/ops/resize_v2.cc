#include "ops/resize_v2.h"
#include <set>
#include <vector>
#include "ops/op_utils.h"
#include "mindapi/src/helper.h"
#include "utils/check_convert_utils.h"

namespace mindspore {
namespace ops {
namespace {
abstract::ShapePtr ResizeV2InferShape(const PrimitivePtr &primitive,
                                      const std::vector<AbstractBasePtr> &input_args) {
  auto op_name = primitive->name();
  MS_EXCEPTION_IF_NULL(input_args[kInputIndex0]);
  auto input_shape = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[kInputIndex0]->BuildShape())[kShape];
  const size_t kDimSize = 4;
  if (input_shape.size() != kDimSize) {
    MS_EXCEPTION(TypeError) << "Dim of x must be 4, but got " << input_shape.size();
  }

  auto sizes_input = input_args[kInputIndex3]->BuildValue();
  if (!sizes_input->isa<AnyValue>() && !sizes_input->isa<None>()) {
    MS_EXCEPTION_IF_NULL(sizes_input);
    auto sizes_tensor = sizes_input->cast<tensor::TensorPtr>();
    if (sizes_tensor == nullptr) {
      MS_EXCEPTION(TypeError) << "For " << op_name << ", the input sizes must be const Tensor.";
    }
    int64_t *sizes = reinterpret_cast<int64_t *>(sizes_tensor->data_c());
    if (sizes[kInputIndex2] == 0 || sizes[kInputIndex3] == 0){
      MS_EXCEPTION(TypeError) << "For " << op_name << ", the value of 'sizes' " 
                              << "must be greater than 0.";
    }
    std::vector<int64_t> output_shape{input_shape[0], input_shape[1], sizes[2], sizes[3]};
    return std::make_shared<abstract::Shape>(output_shape);
  } else {
    ShapeVector output_shape{input_shape[0], input_shape[1], abstract::Shape::kShapeDimAny, abstract::Shape::kShapeDimAny};
    ShapeVector shape_min(output_shape);
    ShapeVector shape_max(output_shape);
    shape_min[2] = 0;
    shape_min[3] = 0;
    shape_max[2] = 10000;
    shape_max[3] = 10000;
    return std::make_shared<abstract::Shape>(output_shape, shape_min, shape_max);
  }
}

TypePtr ResizeV2InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kInt8, kUInt8, kInt16, kInt32, kInt64, kFloat16, kFloat32, kFloat64};
  TypePtr input_type = input_args[kInputIndex0]->BuildType();
  return CheckAndConvertUtils::CheckTypeValid("x", input_type, valid_types, primitive->name());
}
}  // namespace

void ResizeV2::set_coordinate_transformation_mode(const std::string coordinate_transformation_mode) {
  (void)this->AddAttr("coordinate_transformation_mode", api::MakeValue(coordinate_transformation_mode));
}

std::string ResizeV2::get_coordinate_transformation_mode() const {
  auto value_ptr = GetAttr("coordinate_transformation_mode");
  return GetValue<std::string>(value_ptr);
}

void ResizeV2::set_mode(const std::string mode) {
  (void)this->AddAttr("mode", api::MakeValue(mode));
}

std::string ResizeV2::get_mode() const {
  auto value_ptr = GetAttr("mode");
  return GetValue<std::string>(value_ptr);
}

void ResizeV2::Init(const std::string coordinate_transformation_mode, const std::string mode) {
  this->set_coordinate_transformation_mode(coordinate_transformation_mode);
  this->set_mode(mode);
}

AbstractBasePtr ResizeV2Infer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                              const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kInputsNum = 4;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, kInputsNum, primitive->name());
  auto infer_shape = ResizeV2InferShape(primitive, input_args);
  auto infer_type = ResizeV2InferType(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}

REGISTER_HOST_DEPENDS(kNameResizeV2, {3});
MIND_API_OPERATOR_IMPL(ResizeV2, BaseOperator);
REGISTER_PRIMITIVE_EVAL_IMPL(ResizeV2, prim::kPrimResizeV2, ResizeV2Infer, nullptr, true);
}  // namespace ops
}  // namespace mindspore