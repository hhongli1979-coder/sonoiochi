/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include <vector>
#include <memory>
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_ops.h"
#include "infer/ops_func_impl/expand_dims.h"
#include "ops/test_value_utils.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/utils/general_infer_utils.h"

namespace mindspore {
namespace ops {
struct ExpandDimsShapeParams {
  ShapeVector input_x_shape;
  TypePtr input_x_type;
  ValuePtr axis;
  ShapeVector output_shape;
  TypePtr output_type;
};

class TestExpandDims : public TestOps, public testing::WithParamInterface<ExpandDimsShapeParams> {};

TEST_P(TestExpandDims, dyn_shape) {
  const auto &param = GetParam();
  auto input_x = std::make_shared<abstract::AbstractTensor>(param.input_x_type, param.input_x_shape);
  auto expect_shape = std::make_shared<abstract::Shape>(param.output_shape);
  auto expect_dtype = std::make_shared<TensorType>(param.output_type);

  ExpandDimsFuncImpl expand_dims_func_impl;
  auto prim = std::make_shared<Primitive>("ExpandDims");

  auto out_dtype = expand_dims_func_impl.InferType(prim, {input_x, param.axis->ToAbstract()});
  ASSERT_TRUE(*out_dtype == *expect_dtype);
  auto out_shape = expand_dims_func_impl.InferShape(prim, {input_x, param.axis->ToAbstract()});
  ASSERT_TRUE(*out_shape == *expect_shape);
}

INSTANTIATE_TEST_CASE_P(
  TestExpandDims, TestExpandDims,
  testing::Values(ExpandDimsShapeParams{{3, 4, 5}, kFloat32, CreateScalar<int64_t>(2), {3, 4, 1, 5}, kFloat32},
                  ExpandDimsShapeParams{{3, 4, 5}, kInt64, CreateScalar<int64_t>(0), {1, 3, 4, 5}, kInt64},
                  ExpandDimsShapeParams{{3, 4, 5}, kInt64, CreateScalar<int64_t>(-3), {3, 1, 4, 5}, kInt64},
                  ExpandDimsShapeParams{{2, 3, 4, 5}, kInt32, CreateScalar<int64_t>(-2), {2, 3, 4, 1, 5}, kInt32},
                  ExpandDimsShapeParams{{-1, -1, -1}, kUInt64, CreateScalar<int64_t>(2), {-1, -1, 1, -1}, kUInt64},
                  ExpandDimsShapeParams{{-1, -1, -1}, kFloat32, CreateScalar(kValueAny), {-1, -1, -1, -1}, kFloat32},
                  ExpandDimsShapeParams{{-2}, kFloat32, CreateScalar<int64_t>(2), {-2}, kFloat32}));

template <typename T>
tensor::TensorPtr CreateUnsqueezeTensor(const TypeId &type, const ShapeVector &shape, std::vector<T> value) {
  void *data_ptr = &value[0];
  auto tensor = std::make_shared<tensor::Tensor>(type, shape, data_ptr, type);
  return tensor;
}

struct ExpandDimsInferValueParams {
  tensor::TensorPtr input;
  ValuePtr dim;
  tensor::TensorPtr out;
};

class TestExpandDimsInferValue : public TestOps, public testing::WithParamInterface<ExpandDimsInferValueParams> {};

TEST_P(TestExpandDimsInferValue, dyn_shape_infer_value) {
  auto &param = GetParam();
  ASSERT_NE(param.input, nullptr);
  auto input = param.input->ToAbstract();
  ASSERT_NE(param.dim, nullptr);
  auto dim = param.dim->ToAbstract();
  ASSERT_NE(param.out, nullptr);
  auto out = param.out->ToAbstract();
  auto input_args = abstract::AbstractBasePtrList{input, dim, out};
  auto value_opt = abstract::InferValueByFuncImpl(prim::kPrimExpandDims, input_args);
  if (!value_opt.has_value()) {
    MS_LOG(ERROR) << "Log have no infer value implement!";
    ASSERT_TRUE(false);
  }
  auto infer_out = value_opt.value();
  if (infer_out == nullptr) {
    MS_LOG(ERROR) << "Log can not infer value with inputs: " << input_args;
    ASSERT_TRUE(false);
  }
  auto infer_tensor = infer_out->cast<tensor::TensorPtr>();
  ASSERT_NE(infer_tensor, nullptr);
  ASSERT_TRUE(infer_tensor->ValueEqual(*param.out));
}

INSTANTIATE_TEST_CASE_P(
  TestExpandDimsInferValue, TestExpandDimsInferValue,
  testing::Values(ExpandDimsInferValueParams{CreateUnsqueezeTensor<float>(kNumberTypeFloat32, ShapeVector{3}, std::vector<float>{3, 4, 5}),
                                        CreateScalar<int64_t>(2),
                                        CreateUnsqueezeTensor<float>(kNumberTypeFloat32, ShapeVector{4}, std::vector<float>{3, 4, 1, 5})},
                  ExpandDimsInferValueParams{CreateUnsqueezeTensor<float>(kNumberTypeFloat32, ShapeVector{3}, std::vector<float>{3, 4, 5}),
                                        CreateScalar<int64_t>(0),
                                        CreateUnsqueezeTensor<float>(kNumberTypeFloat32, ShapeVector{4}, std::vector<float>{1, 3, 4, 5})}));
}  // namespace ops
}  // namespace mindspore
