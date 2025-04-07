/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
    .FeedInputArgs({InferInfoParam{ShapeVector{5, 4, 5}, kNumberTypeBFloat16},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64,
                                   CreateScalar<int64_t>(2)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64,
                                   CreateScalar<int64_t>(0)}
                    })
    .FeedExpectedOutput({{3, 4, 5}, {2, 4, 5}}, {kNumberTypeBFloat16});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{13, 14, 5}, kNumberTypeBFloat16},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64,
                                   CreateScalar<int64_t>(2)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64,
                                   CreateScalar<int64_t>(1)}
                    })
    .FeedExpectedOutput({{13, 7, 5}, {13, 7, 5}}, {kNumberTypeBFloat16});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{3, 6, 5}, kNumberTypeBFloat16},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64,
                                   CreateScalar<int64_t>(3)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64,
                                   CreateScalar<int64_t>(1)}
                    })
    .FeedExpectedOutput({{3, 2, 5}, {3, 2, 5}, {3, 2, 5}}, {kNumberTypeBFloat16});

  return generator.Generate();
}
}  // namespace

INSTANTIATE_TEST_CASE_P(TensorSplitTensor, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore::ops
