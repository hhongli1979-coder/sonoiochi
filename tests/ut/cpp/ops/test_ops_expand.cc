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

#include "common/common_test.h"
#include "ops/test_ops.h"
#include "ops/ops_func_impl/expand.h"
#include "mindspore/core/utils/tensor_construct_utils.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct ExpandShapeParam {
  ShapeVector x_shape;
  TypePtr x_dtype;
  ShapeVector size_shape;
  std::vector<int64_t> size_value;
  ShapeVector out_shape;
  TypePtr out_dtype;
};

class TestExpand : public TestOps, public testing::WithParamInterface<ExpandShapeParam> {};

TEST_P(TestExpand, dyn_shape) {
  auto &param = GetParam();
  ExpandFuncImpl expand_func_impl;
  auto prim = std::make_shared<Primitive>("Expand");

  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_dtype, param.out_shape);
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_dtype, param.x_shape);

  {
    /* size is tensor */
    auto size_value = const_cast<long *>(param.size_value.data());
    auto size = TensorConstructUtils::CreateTensor(kInt64, param.size_shape, size_value);

    auto out_shape = expand_func_impl.InferShape(prim, {x, size->ToAbstract()});
    ASSERT_TRUE(*out_shape == *expect->GetShape());
    auto out_dtype = expand_func_impl.InferType(prim, {x, size->ToAbstract()});
    ASSERT_TRUE(*out_dtype == *expect->GetType());
  }

  {
    /* size is tuple[int] */
    std::vector<NumberContainer> size_tuple;
    for (auto i : param.size_value) {
      size_tuple.push_back(i);
    }
    auto size = CreateTuple(size_tuple);

    auto out_shape = expand_func_impl.InferShape(prim, {x, size->ToAbstract()});
    ASSERT_TRUE(*out_shape == *expect->GetShape());
    auto out_dtype = expand_func_impl.InferType(prim, {x, size->ToAbstract()});
    ASSERT_TRUE(*out_dtype == *expect->GetType());
  }
}

auto expand_cases = testing::Values(
  /*static */
  ExpandShapeParam{{2}, kFloat32, {3}, {3, 3, 2}, {3, 3, 2}, kFloat32},
  ExpandShapeParam{{2}, kFloat32, {3}, {-1, -1, -1}, {-1, -1, 2}, kFloat32},
  ExpandShapeParam{{1, 1, 2}, kFloat32, {3}, {4, -1, -1}, {4, 1, 2}, kFloat32},
  ExpandShapeParam{{1, 3, 2}, kFloat32, {3}, {3, -1, 2}, {3, 3, 2}, kFloat32},
  ExpandShapeParam{{1, 3, 2}, kFloat32, {3}, {3, 3, 2}, {3, 3, 2}, kFloat32},
  /* -1 */
  ExpandShapeParam{{-1, -1}, kFloat32, {3}, {3, 3, 2}, {3, 3, 2}, kFloat32},
  ExpandShapeParam{{-1, -1, -1}, kFloat32, {3}, {-1, -1, -1}, {-1, -1, -1}, kFloat32},
  ExpandShapeParam{{-1, -1}, kFloat32, {3}, {-1, -1, -1}, {-1, -1, -1}, kFloat32},
  ExpandShapeParam{{1, 3, 2}, kFloat32, {-1}, {}, {-2}, kFloat32},
  ExpandShapeParam{{-1, -1}, kFloat32, {-1}, {}, {-2}, kFloat32},
  /* -2 */
  ExpandShapeParam{{-2}, kFloat32, {3}, {-1, -1, -1}, {-1, -1, -1}, kFloat32},
  ExpandShapeParam{{-2}, kFloat32, {-2}, {}, {-2}, kFloat32},
  ExpandShapeParam{{-2}, kFloat32, {3}, {3, 3, 2}, {3, 3, 2}, kFloat32});

INSTANTIATE_TEST_CASE_P(TestExpand, TestExpand, expand_cases);
}  // namespace ops
}  // namespace mindspore
