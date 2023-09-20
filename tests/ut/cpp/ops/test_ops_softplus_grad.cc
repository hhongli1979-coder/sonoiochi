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
#include <vector>
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ops/nn_op_name.h"
#include "ops/op_name.h"
#include "ops/ops_func_impl/softplus_grad.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "utils/ms_context.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct SoftplusGradParams {
  ShapeVector dy_shape;
  TypePtr dy_type;
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector out_shape;
};

class TestSoftplusGrad : public TestOps, public testing::WithParamInterface<SoftplusGradParams> {};

TEST_P(TestSoftplusGrad, dyn_shape) {
  const auto &param = GetParam();
  auto dy = std::make_shared<abstract::AbstractTensor>(param.dy_type, param.dy_shape);
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(dy, nullptr);
  ASSERT_NE(x, nullptr);
  auto expect_shape = std::make_shared<abstract::TensorShape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(param.x_type);
  DoFuncImplInferAndCompare<ops::SoftplusGradFuncImpl>("SoftplusGrad", {dy, x}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(TestSoftplusGrad, TestSoftplusGrad,
                        testing::Values(SoftplusGradParams{{-1, 2, -1}, kFloat32, {2, -1, -1}, kFloat32, {2, -1, -1}},
                                        SoftplusGradParams{{-2}, kFloat32, {-2}, kFloat32, {-2}},
                                        SoftplusGradParams{{2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32, {2, 3, 4}}));
}  // namespace ops
}  // namespace mindspore
