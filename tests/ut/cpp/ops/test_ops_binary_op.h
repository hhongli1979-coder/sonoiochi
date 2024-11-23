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
#include "ops/test_ops_cmp_utils.h"
#include "ops/utils/general_infer_utils.h"
#include "ir/dtype/number.h"

#ifndef TESTS_UT_CPP_OPS_TEST_OPS_BINARY_OP_H_
#define TESTS_UT_CPP_OPS_TEST_OPS_BINARY_OP_H_
namespace mindspore::ops {
namespace  {
std::vector<GeneralInferParam> prepare_params() {
    GeneralInferParamGenerator generator;
    // static
    // y is number
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{2,3}, kNumberTypeFloat16},
            InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)}
            })
        .FeedExpectedOutput({{2,3}}, {kNumberTypeFloat16});
    // x is number
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)},
            InferInfoParam{ShapeVector{2,3}, kNumberTypeFloat16}
            })
        .FeedExpectedOutput({{2,3}}, {kNumberTypeFloat16});
    // x and y both tensor
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{2,3}, kNumberTypeFloat16},
            {InferInfoParam{ShapeVector{2,3}, kNumberTypeFloat16}}
            })
        .FeedExpectedOutput({{2,3}}, {kNumberTypeFloat16});
    // dynamic shape
    // y is number
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{2, -1}, kNumberTypeFloat16},
            InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)}
            })
        .FeedExpectedOutput({{2, -1}}, {kNumberTypeFloat16});
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat16},
            InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)}
            })
        .FeedExpectedOutput({{-1, -1}}, {kNumberTypeFloat16});
    // x is number
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)},
            InferInfoParam{ShapeVector{2, -1}, kNumberTypeFloat16}
            })
        .FeedExpectedOutput({{2, -1}}, {kNumberTypeFloat16});
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)},
            InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat16}
            })
        .FeedExpectedOutput({{-1, -1}}, {kNumberTypeFloat16});
    // x and y both tensor
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{2,3}, kNumberTypeFloat16},
            {InferInfoParam{ShapeVector{2,3}, kNumberTypeFloat16}}
            })
        .FeedExpectedOutput({{2,3}}, {kNumberTypeFloat16});
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{2, -1}, kNumberTypeFloat16}},
            {InferInfoParam{ShapeVector{2,- 1}, kNumberTypeFloat16}
            })
        .FeedExpectedOutput({{2, -1}}, {kNumberTypeFloat16});
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat16}},
           {InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat16}
            })
        .FeedExpectedOutput({{-1, -1}}, {kNumberTypeFloat16});
    //dynamic rank
    // y is number
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{-2}, kNumberTypeFloat16},
            InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)}
            })
        .FeedExpectedOutput({{-2}}, {kNumberTypeFloat16});
    // x is number
    generator
        .FeedInputArgs(InferInfoParam{ShapeVector{}, kNumberTypeFloat16, CreateScalar<float>(1.0)},
            {InferInfoParam{ShapeVector{-2}, kNumberTypeFloat16},
            })
        .FeedExpectedOutput({{-2}}, {kNumberTypeFloat16});
    // x and y both tensor
    generator
        .FeedInputArgs({InferInfoParam{ShapeVector{-2}, kNumberTypeFloat16},
            {InferInfoParam{ShapeVector{-2}, kNumberTypeFloat16}
            })
        .FeedExpectedOutput({{-2}}, {kNumberTypeFloat16});
    return generator.Generate();
}
} 
INSTANTIATE_TEST_CASE_P(Binary, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore
