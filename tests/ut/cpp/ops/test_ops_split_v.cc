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
#include "ops/ops_func_impl/split_v.h"
#include "include/backend/optimizer/helper.h"
#include "ops/test_value_utils.h"

namespace mindspore {
namespace ops {
struct SplitVShape {
  ShapeVector input_x_shape;
  ValuePtr size_splits;
  int64_t split_dim;
  int64_t num_split;
  std::vector<ShapeVector> out_shape;
};

struct SplitVDType {
  TypePtr input_x_dtype;
  std::vector<TypePtr> out_dtype;
};

class TestSplitV : public TestOps, public testing::WithParamInterface<std::tuple<SplitVShape, SplitVDType>> {};

TEST_P(TestSplitV, dyn_shape) {
  const auto &shape_param = std::get<0>(GetParam());
  const auto &dtype_param = std::get<1>(GetParam());
  auto split_v_func_impl = std::make_shared<SplitVFuncImpl>();
  auto prim = std::make_shared<Primitive>("SplitV");

  auto input_x = std::make_shared<abstract::AbstractTensor>(dtype_param.input_x_dtype, shape_param.input_x_shape);
  ASSERT_NE(input_x, nullptr);
  auto size_splits = shape_param.size_splits->ToAbstract();
  ASSERT_NE(size_splits, nullptr);
  auto split_dim_value = shape_param.split_dim;
  auto num_split_value = shape_param.num_split;

  auto out_shape = shape_param.out_shape;
  ASSERT_TRUE(num_split_value == out_shape.size());
  auto split_dim = CreateScalar(split_dim_value)->ToAbstract();
  auto num_split = CreateScalar(num_split_value)->ToAbstract();

  std::vector<abstract::BaseShapePtr> expect_shape_tuple;
  for (int i = 0; i < out_shape.size(); ++i) {
    expect_shape_tuple.push_back(std::make_shared<abstract::Shape>(out_shape[i]));
  }
  auto expect_shape = std::make_shared<abstract::TupleShape>(expect_shape_tuple);

  auto out_dtype = dtype_param.out_dtype;
  std::vector<TypePtr> expect_dtype_tuple;
  for (int i = 0; i < out_dtype.size(); ++i) {
    expect_dtype_tuple.push_back(std::make_shared<TensorType>(out_dtype[i]));
  }
  auto expect_dtype = std::make_shared<Tuple>(expect_dtype_tuple);

  auto infer_shape = split_v_func_impl->InferShape(prim, {input_x, size_splits, split_dim, num_split});
  ASSERT_NE(infer_shape, nullptr);
  ASSERT_TRUE(*infer_shape == *expect_shape);
  auto infer_dtype = split_v_func_impl->InferType(prim, {input_x, size_splits, split_dim, num_split});
  ASSERT_NE(infer_dtype, nullptr);
  ASSERT_TRUE(*infer_dtype == *expect_dtype);
}

auto SplitVDynTestCase = testing::ValuesIn({
  SplitVShape{{1, 3, 5, 5}, CreateTuple({int64_t(2), int64_t(3)}), 2, 2, {{1, 3, 2, 5}, {1, 3, 3, 5}}},
  SplitVShape{{1, 5, -1, -1}, CreateTuple({int64_t(2), int64_t(3)}), 1, 2, {{1, 2, -1, -1}, {1, 3, -1, -1}}},
  SplitVShape{{1, 3, 5, 5}, CreateTuple({int64_t(2), int64_t(-1)}), 2, 2, {{1, 3, 2, 5}, {1, 3, 3, 5}}},
  SplitVShape{{1, 3, 5, 5}, CreateTuple({int64_t(-1), int64_t(3)}), 2, 2, {{1, 3, 2, 5}, {1, 3, 3, 5}}},
  SplitVShape{{1, 3, 5, 5}, CreateTuple({int64_t(-1), int64_t(3)}), -2, 2, {{1, 3, 2, 5}, {1, 3, 3, 5}}},
});

auto SplitVDTypeTestCase = testing::ValuesIn({
  SplitVDType{kFloat16, {kFloat16, kFloat16}},
  SplitVDType{kFloat32, {kFloat32, kFloat32}},
  SplitVDType{kFloat64, {kFloat64, kFloat64}},
});

INSTANTIATE_TEST_CASE_P(TestSplitVGroup, TestSplitV, testing::Combine(SplitVDynTestCase, SplitVDTypeTestCase));
}  // namespace ops
}  // namespace mindspore