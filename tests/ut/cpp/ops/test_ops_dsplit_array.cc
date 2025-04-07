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
    .FeedInputArgs({InferInfoParam{ShapeVector{3, 4, 5}, kNumberTypeBFloat16},
                    InferInfoParam{ShapeArray{{}, {}}, kNumberTypeInt64,
                                   ValuePtrList{CreateScalar<int64_t>(1),
                                                CreateScalar<int64_t>(2)}}
                    })
    .FeedExpectedOutput({{3, 4, 1}, {3, 4, 1}, {3, 4, 3}}, {kNumberTypeBFloat16});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{4, 4, 6}, kNumberTypeFloat16},
                    InferInfoParam{ShapeArray{{}, {}}, kNumberTypeInt64,
                                   ValuePtrList{CreateScalar<int64_t>(1),
                                                CreateScalar<int64_t>(2)}}
                    })
    .FeedExpectedOutput({{4, 4, 1}, {4, 4, 1}, {4, 4, 4}}, {kNumberTypeFloat16});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{13, 24, 12}, kNumberTypeFloat16},
                    InferInfoParam{ShapeArray{{}, {}}, kNumberTypeInt64,
                                   ValuePtrList{CreateScalar<int64_t>(3),
                                                CreateScalar<int64_t>(8)}}
                    })
    .FeedExpectedOutput({{13, 24, 3}, {13, 24, 5}, {13, 24, 4}}, {kNumberTypeFloat16});

  return generator.Generate();
}
}  // namespace

INSTANTIATE_TEST_CASE_P(DsplitArray, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore::ops
