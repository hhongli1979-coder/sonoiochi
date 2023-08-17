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

#include "ops/test_ops.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/op_name.h"
#include "ops/ops_func_impl/avg_pool_3d_grad.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct AvgPool3DGradShape {
  ValuePtr x_shape;
  ShapeVector grads_shape;
  ShapeVector out_shape;
};

struct AvgPool3DGradDType {
  TypePtr grads_dtype;
  TypePtr out_dtype;
};

class TestAvgPool3DGrad : public TestOps,
                          public testing::WithParamInterface<std::tuple<AvgPool3DGradShape, AvgPool3DGradDType>> {};

TEST_P(TestAvgPool3DGrad, dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());
  auto avg_pool3d_grad_func_impl = std::make_shared<AvgPool3DGradFuncImpl>();
  auto prim = std::make_shared<Primitive>("AvgPool3DGrad");

  auto x_shape = shape_param.x_shape->ToAbstract();
  ASSERT_NE(x_shape, nullptr);
  auto grads = std::make_shared<abstract::AbstractTensor>(dtype_param.grads_dtype, shape_param.grads_shape);
  ASSERT_NE(grads, nullptr);
  auto expect_shape = std::make_shared<abstract::Shape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_dtype);

  auto infer_shape = avg_pool3d_grad_func_impl->InferShape(prim, {x_shape, grads});
  ASSERT_NE(infer_shape, nullptr);
  ASSERT_TRUE(*infer_shape == *expect_shape);
  auto infer_dtype = avg_pool3d_grad_func_impl->InferType(prim, {x_shape, grads});
  ASSERT_NE(infer_dtype, nullptr);
  ASSERT_TRUE(*infer_dtype == *expect_dtype);
}

auto AvgPool3DGradDynTestCase = testing::ValuesIn({
  AvgPool3DGradShape{CreateTuple({int64_t(1), int64_t(3), int64_t(5), int64_t(5), int64_t(5)}), {1, 3, 5, 5, 5}, {1, 3, 5, 5, 5}},
  AvgPool3DGradShape{CreateTuple({int64_t(1), int64_t(3), kValueAny, kValueAny, kValueAny}), {1, 3, -1, -1, -1}, {1, 3, -1, -1, -1}},
  AvgPool3DGradShape{
    CreateTuple({kValueAny, kValueAny, kValueAny, kValueAny, kValueAny}), {-1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1}},
  AvgPool3DGradShape{CreateTuple({int64_t(1), int64_t(3), int64_t(5), int64_t(5), int64_t(5)}), {-2}, {1, 3, 5, 5, 5}},
});

auto AvgPool3DGradDTypeTestCase = testing::ValuesIn({
  AvgPool3DGradDType{kFloat16, kFloat16},
  AvgPool3DGradDType{kFloat32, kFloat32},
  AvgPool3DGradDType{kFloat64, kFloat64},
});

INSTANTIATE_TEST_CASE_P(TestAvgPool3DGradGroup, TestAvgPool3DGrad,
                        testing::Combine(AvgPool3DGradDynTestCase, AvgPool3DGradDTypeTestCase));
}  // namespace ops
}  // namespace mindspore
