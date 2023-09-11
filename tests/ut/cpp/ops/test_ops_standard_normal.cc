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
#include "include/backend/optimizer/helper.h"
#include "ir/dtype/type.h"
#include "ir/primitive.h"
#include "ops/ops_func_impl/standard_normal.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "utils/tensor_construct_utils.h"

namespace mindspore {
namespace ops {
struct SNParams {
  bool is_dyn_len;
  ValuePtr shape;
  ValuePtr seed;
  ValuePtr seed1;
  ShapeVector expect_shape;
};

class TestStandardNormal : public TestOps, public testing::WithParamInterface<SNParams> {};

TEST_P(TestStandardNormal, dyn_shape) {
  const auto &param = GetParam();
  abstract::AbstractTuplePtr shape{nullptr};
  if (param.is_dyn_len) {
    shape = std::make_shared<abstract::AbstractTuple>(std::vector<abstract::AbstractBasePtr>{});
    shape->CheckAndConvertToDynamicLenSequence();
  } else {
    shape = param.shape->ToAbstract()->cast<abstract::AbstractTuplePtr>();
  }
  auto seed = param.seed->ToAbstract();
  auto seed1 = param.seed1->ToAbstract();
  auto expect_shape = std::make_shared<abstract::TensorShape>(param.expect_shape);
  auto expect_type = std::make_shared<TensorType>(kFloat32);
  DoFuncImplInferAndCompare<StandardNormalFuncImpl>("StandardNormal", {shape, seed, seed1}, expect_shape, expect_type);
}

INSTANTIATE_TEST_CASE_P(
  TestStandardNormal, TestStandardNormal,
  testing::Values(SNParams{true, CreatePyIntTuple({}), CreateScalar(kValueAny), CreatePyInt(1), {-2}},
                  SNParams{false, CreatePyIntTuple({2, 4, 4}), CreateScalar(kValueAny), CreatePyInt(1), {2, 4, 4}},
                  SNParams{
                    false, CreatePyIntTuple({kValueAny, 4, 4}), CreatePyInt(0), CreateScalar(kValueAny), {-1, 4, 4}},
                  SNParams{false,
                           CreatePyIntTuple({kValueAny, kValueAny, kValueAny}),
                           CreateScalar(kValueAny),
                           CreateScalar(kValueAny),
                           {-1, -1, -1}}));
}  // namespace ops
}  // namespace mindspore
