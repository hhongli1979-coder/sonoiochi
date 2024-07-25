/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ops/test_ops.h"
#include "ops/test_value_utils.h"
#include "ops/ops_func_impl/histc.h"

namespace mindspore {
namespace ops {
struct HistcShapeParams {
  ShapeVector input_shape;
  TypePtr input_type;
  ValuePtr bins;
  ValuePtr min;
  ValuePtr max;
  ShapeVector output_shape;
  TypePtr output_type;
};

class TestHistc : public TestOps, public testing::WithParamInterface<HistcShapeParams> {};

TEST_P(TestHistc, dyn_shape) {
  const auto &param = GetParam();
  auto input = std::make_shared<abstract::AbstractTensor>(param.input_type, param.input_shape);
  auto bins = param.bins->ToAbstract();
  auto min = param.min->ToAbstract();
  auto max = param.max->ToAbstract();

  auto expect = std::make_shared<abstract::AbstractTensor>(param.output_type, param.output_shape);

  HistcFuncImpl histc_func_impl;
  auto prim = std::make_shared<Primitive>("Histc");
  auto out_shape = histc_func_impl.InferShape(prim, {input, bins, min, max});
  ASSERT_TRUE(*out_shape == *expect->GetShape());
  auto out_dtype = histc_func_impl.InferType(prim, {input, bins, min, max});
  ASSERT_TRUE(*out_dtype == *expect->GetType());
}

INSTANTIATE_TEST_CASE_P(
  TestHistc, TestHistc,
  testing::Values(
    HistcShapeParams{
      {3}, kInt32, CreateScalar<int64_t>(4), CreateScalar<float>(0.0), CreateScalar<float>(3.0), {4}, kInt32},
    HistcShapeParams{
      {3}, kFloat16, CreateScalar<int64_t>(4), CreateScalar<float>(0.0), CreateScalar<float>(3.0), {4}, kInt32},
    HistcShapeParams{
      {3}, kFloat32, CreateScalar<int64_t>(4), CreateScalar<float>(0.0), CreateScalar<float>(3.0), {4}, kInt32}));

}  // namespace ops
}  // namespace mindspore
