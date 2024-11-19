#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "gtest/gtest.h"
#include "utils/check_convert_utils.h"
#include "ir/primitive.h"
#include "infer/ops_func_impl/index_copy.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct IndexCopyGeneralInferParams {
  ShapeVector x_shape;           // input tensor shape
  TypePtr x_type;                // input tensor type
  ValuePtr dim;                  // dimension to copy
  ShapeVector index_shape;       // index tensor shape
  TypePtr index_type;            // index tensor type
  ShapeVector y_shape;           // source tensor shape
  TypePtr y_type;                // source tensor type
  ShapeVector expect_shape;      // expected output shape
  TypePtr expect_type;           // expected output type
};

class TestIndexCopyGeneralInfer : public TestOps, public testing::WithParamInterface<IndexCopyGeneralInferParams> {};

void PrintShapeVector(const ShapeVector& shape, const std::string& name) {
  std::cout << name << " shape: [";
  for (size_t i = 0; i < shape.size(); ++i) {
    std::cout << shape[i];
    if (i != shape.size() - 1) {
      std::cout << ", ";
    }
  }
  std::cout << "]" << std::endl;
}

void PrintType(const TypePtr& type, const std::string& name) {
  if (type != nullptr) {
    std::cout << name << " type: " << type->ToString() << std::endl;
  } else {
    std::cout << name << " type: nullptr" << std::endl;
  }
}

TEST_P(TestIndexCopyGeneralInfer, dyn_shape) {
  const auto &param = GetParam();

  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  auto dim = param.dim->ToAbstract();
  auto index = std::make_shared<abstract::AbstractTensor>(param.index_type, param.index_shape);
  auto y = std::make_shared<abstract::AbstractTensor>(param.y_type, param.y_shape);

  IndexCopyFuncImpl index_copy_func_impl;
  auto prim = std::make_shared<Primitive>("IndexCopy");

  auto infer_shape = index_copy_func_impl.InferShape(prim, {x, dim, index, y});
  auto expect_shape = std::make_shared<abstract::Shape>(param.expect_shape);


  auto infer_dtype = index_copy_func_impl.InferType(prim, {x, dim, index, y});
  auto expect_type = std::make_shared<TensorType>(param.expect_type);

  ShapeCompare(infer_shape, expect_shape);
  TypeCompare(infer_dtype, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  IndexCopyGeneralInfer, TestIndexCopyGeneralInfer,
  testing::Values(
    IndexCopyGeneralInferParams{{2, 3}, kFloat32, CreateScalar<int64_t>(1), {2}, kInt64, {2, 3}, kFloat32, {2, 3}, kFloat32},
    IndexCopyGeneralInferParams{{2, -1}, kFloat32, CreateScalar<int64_t>(0), {2}, kInt64, {1, 3}, kFloat32, {2, 3}, kFloat32},
    IndexCopyGeneralInferParams{{-1, -1}, kFloat32, CreateScalar<int64_t>(0), {2}, kInt64, {-1, -1}, kFloat32, {-1, -1}, kFloat32},
    IndexCopyGeneralInferParams{{-2}, kFloat32, CreateScalar<int64_t>(1), {2}, kInt64, {-2}, kFloat32, {-2}, kFloat32},
    IndexCopyGeneralInferParams{{3, -1}, kFloat32, CreateScalar<int64_t>(0), {2}, kInt64, {2, 4}, kFloat32, {3, 4}, kFloat32},
    IndexCopyGeneralInferParams{{-1, -1}, kFloat32, CreateScalar<int64_t>(1), {2}, kInt64, {-1, -1}, kFloat32, {-1, -1}, kFloat32},
    IndexCopyGeneralInferParams{{4, 3, -1}, kFloat32, CreateScalar<int64_t>(1), {3}, kInt64, {4, 3, 5}, kFloat32, {4, 3, 5}, kFloat32}
  ));
}  // namespace ops
}  // namespace mindspore
