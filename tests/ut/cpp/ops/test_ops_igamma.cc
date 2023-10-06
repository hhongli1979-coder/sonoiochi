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
#include "ir/primitive.h"
#include "utils/tensor_construct_utils.h"
#include "abstract/dshape.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/ops_func_impl/igamma.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {

struct IgammaShape {
  ShapeVector a_shape;
  ShapeVector x_shape;
  ShapeVector out_shape;
};
struct IgammaType {
  TypePtr a_type;
  TypePtr x_type;
  TypePtr out_type;
};

class TestIgamma : public TestOps, public testing::WithParamInterface<std::tuple<IgammaShape, IgammaType>> {};

TEST_P(TestIgamma, igamma_dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());

  IgammaFuncImpl igamma_func_impl;
  auto prim = std::make_shared<Primitive>("Igamma");
  auto a = std::make_shared<abstract::AbstractTensor>(dtype_param.a_type, shape_param.a_shape);
  auto x = std::make_shared<abstract::AbstractTensor>(dtype_param.x_type, shape_param.x_shape);
  auto expect_shape = std::make_shared<abstract::TensorShape>(shape_param.out_shape);
  auto expect_dtype = std::make_shared<TensorType>(dtype_param.out_type);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(x, nullptr);

  auto out_shape = igamma_func_impl.InferShape(prim, {a, x});
  ASSERT_TRUE(*out_shape == *expect_shape);
  auto out_dtype = igamma_func_impl.InferType(prim, {a, x});
  ASSERT_TRUE(*out_dtype == *expect_dtype);
}

auto IgammaOpShapeTestCases = testing::ValuesIn({
  /* static */
  IgammaShape{{2, 3}, {2, 1}, {2, 3}},
  IgammaShape{{4, 4, 3, 2}, {1, 4, 3, 2}, {4, 4, 3, 2}},
  // /* dynamic shape */
  IgammaShape{{-1}, {1}, {-1}},
  IgammaShape{{1, -1}, {2, 3}, {2, 3}},
  IgammaShape{{-1, -1}, {2, 3}, {2, 3}},
  IgammaShape{{-1, -1}, {1, 3}, {-1, 3}},
  IgammaShape{{1, 1, -1}, {-1, -1, 1}, {-1, -1, -1}},
  IgammaShape{{5, 3, -1}, {3, -1, -1, 2}, {3, 5, 3, 2}},
  IgammaShape{{2, 1, 1, -1}, {-1, -1, 1}, {2, -1, -1, -1}},
  IgammaShape{{4, 1, -1, 9}, {3, -1, 4, -1, 5, 9}, {3, -1, 4, -1, 5, 9}},
  IgammaShape{{3, -1, 4, -1, 5, 9, 3, 1}, {5, -1, -1, -1}, {3, -1, 4, -1, 5, 9, 3, -1}},
  /* dynamic rank */
  IgammaShape{{-2}, {3, -1}, {-2}},
  IgammaShape{{3, -1}, {-2}, {-2}},
  IgammaShape{{-2}, {-2}, {-2}},
});

auto IgammaOpTypeTestCases = testing::ValuesIn({
  IgammaType{kFloat32, kFloat32, kFloat32},
  IgammaType{kFloat64, kFloat64, kFloat64},
});

INSTANTIATE_TEST_CASE_P(TestIgamma, TestIgamma, testing::Combine(IgammaOpShapeTestCases, IgammaOpTypeTestCases));

}  // namespace ops
}  // namespace mindspore
