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
#include "ops/ops_func_impl/col2im.h"
#include "ops/op_name.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct Col2ImParams {
  ShapeVector x_shape;
  TypePtr x_type;
  ShapeVector output_size;
  ShapeVector kernel_size;
  ShapeVector dilation;
  ShapeVector padding;
  ShapeVector stride;
  ShapeVector out_shape;
  TypePtr out_type;
};

abstract::AbstractTuplePtr CreateAbsTupleArg(const ShapeVector ele_shape) {
  AbstractBasePtrList list1;
  for (auto elem : ele_shape) {
    if (elem == -1) {
      auto s_elem = std::make_shared<abstract::AbstractScalar>(kInt64);
      list1.push_back(s_elem);
    } else {
      auto s_elem = std::make_shared<abstract::AbstractScalar>(elem);
      list1.push_back(s_elem);
    }
  }
  auto input_1 = std::make_shared<abstract::AbstractTuple>(list1);
  return input_1;
}

class TestCol2Im : public TestOps, public testing::WithParamInterface<Col2ImParams> {};

TEST_P(TestCol2Im, dyn_shape) {
  const auto &param = GetParam();
  auto x = std::make_shared<abstract::AbstractTensor>(param.x_type, param.x_shape);
  ASSERT_NE(x, nullptr);
  auto output_size = CreateAbsTupleArg(param.output_size);
  auto kernel_size = CreateAbsTupleArg(param.kernel_size);
  auto dilation = CreateAbsTupleArg(param.dilation);
  auto padding = CreateAbsTupleArg(param.padding);
  auto stride = CreateAbsTupleArg(param.stride);
  auto expect_shape = std::make_shared<abstract::Shape>(param.out_shape);
  auto expect_type = std::make_shared<TensorType>(param.out_type);
  std::vector<AbstractBasePtr> input_args{x, output_size, kernel_size, dilation, padding, stride};
  DoFuncImplInferAndCompare<Col2ImFuncImpl>("Col2Im", input_args, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestCol2ImGroup, TestCol2Im,
  testing::Values(
    Col2ImParams{{16, 16, 4, 25}, kFloat32, {8, 8}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {16, 16, 8, 8}, kFloat32},
    Col2ImParams{{16, -1, 4, 25}, kFloat32, {8, 8}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {16, -1, 8, 8}, kFloat32},
    Col2ImParams{{-1, 16, -1, 25}, kFloat32, {8, 8}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {-1, 16, 8, 8}, kFloat32},
    Col2ImParams{{-2}, kFloat32, {8, 8}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {-1, -1, 8, 8}, kFloat32},
    Col2ImParams{{16, 16, 4, 25}, kFloat32, {8, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {16, 16, 8, -1}, kFloat32},
    Col2ImParams{{16, -1, 4, 25}, kFloat32, {8, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {16, -1, 8, -1}, kFloat32},
    Col2ImParams{{-1, 16, -1, 25}, kFloat32, {8, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {-1, 16, 8, -1}, kFloat32},
    Col2ImParams{{-2}, kFloat32, {8, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {-1, -1, 8, -1}, kFloat32},
    Col2ImParams{{16, 16, 4, 25}, kFloat32, {-1, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {16, 16, -1, -1}, kFloat32},
    Col2ImParams{{16, -1, 4, 25}, kFloat32, {-1, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {16, -1, -1, -1}, kFloat32},
    Col2ImParams{{-1, 16, -1, 25}, kFloat32, {-1, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {-1, 16, -1, -1}, kFloat32},
    Col2ImParams{{-2}, kFloat32, {-1, -1}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {-1, -1, -1, -1}, kFloat32},
    // Any of the attr's values is ValueAny, skip check.
    Col2ImParams{{16, 16, 4, 25}, kFloat32, {8, 8}, {-1, 2}, {2, 2}, {2, 2}, {2, 2}, {16, 16, 8, 8}, kFloat32},
    Col2ImParams{{16, -1, 4, 25}, kFloat32, {8, 8}, {2, -1}, {2, 2}, {2, 2}, {2, 2}, {16, -1, 8, 8}, kFloat32},
    Col2ImParams{{-1, 16, -1, 25}, kFloat32, {8, 8}, {2, 2}, {-1, 2}, {2, 2}, {2, 2}, {-1, 16, 8, 8}, kFloat32},
    Col2ImParams{{16, 16, 4, 25}, kFloat32, {8, -1}, {2, 2}, {2, -1}, {2, 2}, {2, 2}, {16, 16, 8, -1}, kFloat32},
    Col2ImParams{{16, -1, 4, 25}, kFloat32, {8, -1}, {2, 2}, {2, 2}, {-1, 2}, {2, 2}, {16, -1, 8, -1}, kFloat32},
    Col2ImParams{{-1, 16, -1, 25}, kFloat32, {8, -1}, {2, 2}, {2, 2}, {2, -1}, {2, 2}, {-1, 16, 8, -1}, kFloat32},
    Col2ImParams{{16, 16, 4, 25}, kFloat32, {-1, -1}, {2, 2}, {2, 2}, {2, 2}, {-1, 2}, {16, 16, -1, -1}, kFloat32},
    Col2ImParams{{16, -1, 4, 25}, kFloat32, {-1, -1}, {2, 2}, {2, 2}, {2, 2}, {2, -1}, {16, -1, -1, -1}, kFloat32},
    Col2ImParams{
      {-1, 16, -1, 25}, kFloat32, {-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}, {-1, -1}, {-1, 16, -1, -1}, kFloat32}));
}  // namespace ops
}  // namespace mindspore
