#include "ops/qr.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "abstract/ops/primitive_infer_map.h"
#include "mindapi/src/helper.h"

namespace mindspore {
namespace ops {
namespace {
abstract::TupleShapePtr QrInferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t kDimLeastNum = 2;
  const int64_t kDimPenultimateNum = 2;
  auto x_shape_map = CheckAndConvertUtils::ConvertShapePtrToShapeMap(input_args[0]->BuildShape());
  auto x_shape = x_shape_map[kShape];
  (void)CheckAndConvertUtils::CheckInteger("rank of argument[x]", SizeToLong(x_shape.size()), kGreaterEqual,
                                           kDimLeastNum, primitive->name());

  bool full_matrices_attr = GetValue<bool>(primitive->GetAttr("full_matrices"));
  std::vector<int64_t> out_q_dims(x_shape.begin(), x_shape.end());
  std::vector<int64_t> out_r_dims(x_shape.begin(), x_shape.end());
  if (full_matrices_attr) {
    out_q_dims[out_q_dims.size() - 1] = out_q_dims[out_q_dims.size() - kDimPenultimateNum];
  } else {
    auto p = std::min(x_shape[x_shape.size() - kDimPenultimateNum], x_shape[x_shape.size() - 1]);
    out_q_dims[out_q_dims.size() - 1] = p;
    out_r_dims[out_r_dims.size() - kDimPenultimateNum] = p;
  }
  abstract::ShapePtr q_shape = std::make_shared<abstract::Shape>(out_q_dims);
  abstract::ShapePtr r_shape = std::make_shared<abstract::Shape>(out_r_dims);
  return std::make_shared<abstract::TupleShape>(std::vector<abstract::BaseShapePtr>{q_shape, r_shape});
}

TuplePtr QrInferType(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_args) {
  const std::set<TypePtr> valid_types = {kFloat16, kFloat32, kFloat64, kComplex64, kComplex128};
  auto out_type =
    CheckAndConvertUtils::CheckTensorTypeValid("x", input_args[0]->BuildType(), valid_types, prim->name());
  return std::make_shared<Tuple>(std::vector<TypePtr>{out_type, out_type});
}
}  // namespace

void Qr::Init(const bool full_matrices) { set_full_matrices(full_matrices); }
void Qr::set_full_matrices(const bool full_matrices) { (void)this->AddAttr(kFull_Matrices, api::MakeValue(full_matrices)); }
bool Qr::get_full_matrices() const { return GetValue<bool>(GetAttr(kFull_Matrices)); }


MIND_API_OPERATOR_IMPL(Qr, BaseOperator);
AbstractBasePtr QrInfer(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                        const std::vector<AbstractBasePtr> &input_args) {
  MS_EXCEPTION_IF_NULL(primitive);
  const int64_t input_num = 1;
  CheckAndConvertUtils::CheckInputArgs(input_args, kEqual, input_num, primitive->name());
  auto infer_type = QrInferType(primitive, input_args);
  auto infer_shape = QrInferShape(primitive, input_args);
  return abstract::MakeAbstract(infer_shape, infer_type);
}
REGISTER_PRIMITIVE_EVAL_IMPL(Qr, prim::kPrimQr, QrInfer, nullptr, true);
}  // namespace ops
}  // namespace mindspore