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
#include "ops/ops_func_impl/zeta.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "common/common_test.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"

namespace mindspore::ops {
struct ZetaParams {
  ShapeVector x1_shape;
  TypePtr x1_type;
  ShapeVector x2_shape;
  TypePtr x2_type;
  ShapeVector out_shape;
  TypePtr out_type;
  std::string op_name;
};

class TestZeta : public TestOps, public testing::WithParamInterface<ZetaParams> {};

TEST_P(TestZeta, dyn_shape) {
  const auto &param = GetParam();

  auto x1 = std::make_shared<abstract::AbstractTensor>(param.x1_type, param.x1_shape);
  ASSERT_NE(x1, nullptr);
  auto x2 = std::make_shared<abstract::AbstractTensor>(param.x2_type, param.x2_shape);
  ASSERT_NE(x2, nullptr);

  auto expect_shape = std::make_shared<abstract::Shape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(param.out_type);
  DoFuncImplInferAndCompare<ZetaFuncImpl>("Zeta", abstract::AbstractBasePtrList{x1, x2}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(TestZeta, TestZeta,
                        testing::Values(ZetaParams{{-2}, kFloat32, {-2}, kFloat32, {-2}, kFloat32},
                                        ZetaParams{{2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32},
                                        ZetaParams{{}, kFloat32, {}, kFloat32, {}, kFloat32},
                                        ZetaParams{{-1, 3, 4}, kFloat32, {-1, 3, 4}, kFloat32, {-1, 3, 4}, kFloat32},
                                        ZetaParams{{-1, 3, -1}, kFloat32, {2, -1, 4}, kFloat32, {2, 3, 4}, kFloat32},
                                        ZetaParams{{-2}, kFloat32, {2, 3, 4}, kFloat32, {2, 3, 4}, kFloat32},
                                        ZetaParams{{-2}, kFloat32, {2, -1, 4}, kFloat32, {2, -1, 4}, kFloat32}));
}  // namespace mindspore::ops
