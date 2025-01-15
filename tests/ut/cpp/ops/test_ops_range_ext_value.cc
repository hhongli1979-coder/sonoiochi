
#include <cmath>
#include <memory>
#include "common/common_test.h"
#include "infer/ops_func_impl/log.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive.h"
#include "abstract/abstract_value.h"
#include "abstract/ops/primitive_infer_map.h"

namespace mindspore::ops {
namespace {
template <typename T>
tensor::TensorPtr CreateTensor(const TypeId &dtype, const ShapeVector &shape, std::vector<T> value) {
  void *data_ptr = &value[0];
  auto tensor = std::make_shared<tensor::Tensor>(dtype, shape, data_ptr, dtype);
  return tensor;
}

static auto dtype_float64 = std::make_shared<Int64Imm>(kNumberTypeFloat64)->ToAbstract();
static auto dtype_float32 = std::make_shared<Int64Imm>(kNumberTypeFloat32)->ToAbstract();
static auto dtype_int64 = std::make_shared<Int64Imm>(kNumberTypeInt64)->ToAbstract();
static auto dtype_int32 = std::make_shared<Int64Imm>(kNumberTypeInt32)->ToAbstract();
static auto dtype_bfloat16 = std::make_shared<Int64Imm>(kNumberTypeBFloat16)->ToAbstract();
}  // namespace

struct RangeExtInferValueParams {
  AbstractBasePtr start;
  AbstractBasePtr end;
  AbstractBasePtr step;
  AbstractBasePtr dtype;
  tensor::TensorPtr out;
};
class TestRangeExtInferValue : public TestOps, public testing::WithParamInterface<RangeExtInferValueParams> {};

TEST_P(TestRangeExtInferValue, dyn_shape_infer_value) {
  const auto &param = GetParam();

  auto input_args = abstract::AbstractBasePtrList{param.start, param.end, param.step, param.dtype};
  auto value_opt = abstract::InferValueByFuncImpl(prim::kPrimRangeExt, input_args);
  if (!value_opt.has_value()) {
    ASSERT_TRUE(false);
  }
  auto infer_out = value_opt.value();

  if (infer_out == nullptr) {
    ASSERT_TRUE(false);
  }
  auto infer_tensor = infer_out->cast<tensor::TensorPtr>();

  ASSERT_NE(infer_tensor, nullptr);
  ASSERT_TRUE(infer_tensor->ValueEqual(*param.out));
}

#define RANGEEXT_FP32(x) static_cast<float>(x)
#define RANGEEXT_INT64(x) static_cast<int64_t>(x)

INSTANTIATE_TEST_CASE_P(
  TestRangeExtInferValue, TestRangeExtInferValue,
  testing::Values(
    RangeExtInferValueParams{
      CreateScalar<double>(0)->ToAbstract(), CreateScalar<double>(4)->ToAbstract(),
      CreateScalar<double>(1)->ToAbstract(), dtype_float32,
      CreateTensor<float>(kNumberTypeFloat32, ShapeVector{5},
                          std::vector<float>{RANGEEXT_FP32(0), RANGEEXT_FP32(1), RANGEEXT_FP32(2), RANGEEXT_FP32(3),
                                             RANGEEXT_FP32(4)})},
    RangeExtInferValueParams{CreateScalar<double>(3.5)->ToAbstract(), CreateScalar<double>(0)->ToAbstract(),
                             CreateScalar<double>(-1)->ToAbstract(), dtype_float32,
                             CreateTensor<float>(kNumberTypeFloat32, ShapeVector{4},
                                                 std::vector<float>{RANGEEXT_FP32(3.5), RANGEEXT_FP32(2.5),
                                                                    RANGEEXT_FP32(1.5), RANGEEXT_FP32(0.5)})},
    RangeExtInferValueParams{
      CreateScalar<double>(4)->ToAbstract(), CreateScalar<double>(0)->ToAbstract(),
      CreateScalar<double>(-1)->ToAbstract(), dtype_float32,
      CreateTensor<float>(kNumberTypeFloat32, ShapeVector{5},
                          std::vector<float>{RANGEEXT_FP32(4), RANGEEXT_FP32(3), RANGEEXT_FP32(2), RANGEEXT_FP32(1),
                                             RANGEEXT_FP32(0)})},
    RangeExtInferValueParams{CreateScalar<int64_t>(0)->ToAbstract(), CreateScalar<double>(3.5)->ToAbstract(),
                             CreateScalar<double>(1)->ToAbstract(), dtype_int64,
                             CreateTensor<int64_t>(kNumberTypeInt64, ShapeVector{4},
                                                   std::vector<int64_t>{RANGEEXT_INT64(0), RANGEEXT_INT64(1),
                                                                        RANGEEXT_INT64(2), RANGEEXT_INT64(3)})}));

}  // namespace mindspore::ops
