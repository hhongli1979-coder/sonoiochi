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
 * distributed under the License is distributed on an "AS IS" BASIS,s
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ops/utils/general_infer_utils.h"
#include <memory>
#include "common/common_test.h"
#include "ops/test_ops.h"
#include "ops/test_ops_cmp_utils.h"
#include "ops/test_value_utils.h"
#include "infer/ops_func_impl/equal_ext.h"

namespace mindspore::ops {
namespace {
std::vector<GeneralInferParam> prepare_params() {
  GeneralInferParamGenerator generator;
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 5, 6}, kNumberTypeInt8},
                    InferInfoParam{ShapeVector{2, 3, 5, 6}, kNumberTypeInt8}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 4}, kNumberTypeInt16},
                    InferInfoParam{ShapeVector{2, 3, 4}, kNumberTypeInt16}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 5}, kNumberTypeInt32},
                    InferInfoParam{ShapeVector{2, 3, 5}, kNumberTypeInt32}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3}, kNumberTypeInt64},
                    InferInfoParam{ShapeVector{2, 3}, kNumberTypeInt64}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 3}, kNumberTypeUInt8},
                    InferInfoParam{ShapeVector{2, 3, 3}, kNumberTypeUInt8}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3}, kNumberTypeFloat16},
                    InferInfoParam{ShapeVector{2, 3}, kNumberTypeFloat16}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, -1}, kNumberTypeFloat32},
                    InferInfoParam{ShapeVector{2, -1}, kNumberTypeFloat32}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat64},
                    InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat64}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{-2}, kNumberTypeBFloat16},
                    InferInfoParam{ShapeVector{-2}, kNumberTypeBFloat16}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  return generator.Generate();
}
}  // namespace

struct EqualExtInferValueParams {
  tensor::TensorPtr x;
  tensor::TensorPtr y;
  tensor::TensorPtr out;
};

template <typename T>
tensor::TensorPtr CreateEqualExtTensor(const TypeId &type, const ShapeVector &shape, std::vector<T> value) {
  void *data_ptr = &value[0];
  auto tensor = std::make_shared<tensor::Tensor>(type, shape, data_ptr, type);
  return tensor;
}

tensor::TensorPtr CreateLogEqualExtTensor() {
  bool value[0] = {false};
  void *data_ptr = &value[0];
  auto tensor = std::make_shared<tensor::Tensor>(kNumberTypeBool, ShapeVector{1}, data_ptr, kNumberTypeBool);
  return tensor;
}

class TestEqualExtInferValue : public TestOps, public testing::WithParamInterface<EqualExtInferValueParams> {};

TEST_P(TestEqualExtInferValue, not_equal_infer_value) {
  auto &param = GetParam();
  ASSERT_NE(param.x, nullptr);
  auto x = param.x->ToAbstract();
  ASSERT_NE(param.y, nullptr);
  auto y = param.y->ToAbstract();
  auto input_args = abstract::AbstractBasePtrList{x, y};
  auto value_opt = abstract::InferValueByFuncImpl(prim::kPrimEqualExt, input_args);
  if (!value_opt.has_value()) {
    MS_LOG(ERROR) << "Log have no infer value implement!";
    ASSERT_TRUE(false);
  }
  auto infer_out = value_opt.value();
  if (infer_out == nullptr) {
    MS_LOG(ERROR) << "Log can not infer value with inputs: " << input_args;
    ASSERT_TRUE(false);
  }
  auto infer_tensor = infer_out->cast<tensor::TensorPtr>();
  ASSERT_NE(infer_tensor, nullptr);
  ASSERT_TRUE(infer_tensor->ValueEqual(*param.out));
}

INSTANTIATE_TEST_CASE_P(
  TestEqualExtInferValue, TestEqualExtInferValue,
  testing::Values(EqualExtInferValueParams{CreateEqualExtTensor<int64_t>(kNumberTypeInt64, ShapeVector{4}, std::vector<int64_t>{1, 2, 3, 4}),
                                           CreateEqualExtTensor<int64_t>(kNumberTypeInt64, ShapeVector{4}, std::vector<int64_t>{1, 1, 3, 4}),
                                           CreateLogEqualExtTensor()}));

INSTANTIATE_TEST_CASE_P(EqualExt, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore::ops
