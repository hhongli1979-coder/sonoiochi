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

#include "ops/utils/general_infer_utils.h"

namespace mindspore::ops {
namespace {
std::vector<GeneralInferParam> prepare_params() {
  GeneralInferParamGenerator generator;
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3}, kNumberTypeInt64},
                    InferInfoParam{ShapeVector{}, kMetaTypeNone, mindspore::kNone},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, MakeValue<bool>(false)}})
    .FeedExpectedOutput({{}, {}}, {kNumberTypeInt64, kNumberTypeInt64});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{1, 3}, kNumberTypeInt32},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, MakeValue<int64_t>(1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, MakeValue<bool>(true)}})
    .FeedExpectedOutput({{1, 1}, {1, 1}}, {kNumberTypeInt32, kNumberTypeInt32});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{-1, -1}, kNumberTypeInt16},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, MakeValue<int64_t>(1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, MakeValue<bool>(true)}})
    .FeedExpectedOutput({{-1, 1}, {-1, 1}}, {kNumberTypeInt16, kNumberTypeInt16});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{-2}, kNumberTypeBool},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, MakeValue<int64_t>(1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, MakeValue<bool>(true)}})
    .FeedExpectedOutput({{-2}, {-2}}, {kNumberTypeBool, kNumberTypeBool});
  return generator.Generate();
}
}  // namespace

INSTANTIATE_TEST_CASE_P(Aminmax, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore::ops
