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
#include <memory>
#include "ops/ops_func_impl/trace_grad.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"

namespace mindspore {
namespace ops {
struct TraceGradParams {
  TraceGradParams(const TypePtr &type, const ShapeVector &shape, const ShapeVector &output_shape)
      : y_grad_type(type), x_shape(shape), out_shape(output_shape) {}
  TraceGradParams(const TypePtr &type, const ShapeVector &shape, bool shape_value_is_known,
                  const ShapeVector &output_shape)
      : y_grad_type(type), x_shape(shape), x_shape_value_known(shape_value_is_known), out_shape(output_shape) {}

  TypePtr y_grad_type;
  ShapeVector x_shape;
  bool x_shape_value_known{false};
  ShapeVector out_shape;
};

class TestTraceGrad : public TestOps, public testing::WithParamInterface<TraceGradParams> {};

TEST_P(TestTraceGrad, dyn_shape) {
  const auto &param = GetParam();

  auto y_grad = std::make_shared<abstract::AbstractScalar>(kValueAny, param.y_grad_type);
  ASSERT_NE(y_grad, nullptr);

  abstract::AbstractBasePtr x_shape;
  if (param.x_shape_value_known) {
    auto tensor_ptr = std::make_shared<tensor::Tensor>(param.out_shape, kInt64);
    x_shape = tensor_ptr->ToAbstract();
  } else {
    x_shape = std::make_shared<abstract::AbstractTensor>(kInt64, param.x_shape);
  }
  ASSERT_NE(x_shape, nullptr);

  auto expect_shape = std::make_shared<abstract::Shape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(param.y_grad_type);

  DoFuncImplInferAndCompare("TraceGrad", abstract::AbstractBasePtrList{y_grad, x_shape}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(TestTraceGrad, TestTraceGrad,
                        testing::Values(TraceGradParams{kFloat32, {2}, true, {3, 4}},
                                        TraceGradParams{kFloat32, {2}, true, {-1, 4}},
                                        TraceGradParams{kFloat32, {2}, {-1, -1}},
                                        TraceGradParams{kFloat32, {-1}, {-1, -1}},
                                        TraceGradParams{kFloat32, {-2}, {-1, -1}}));
}  // namespace ops
}  // namespace mindspore
