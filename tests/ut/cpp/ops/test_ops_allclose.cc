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
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"

namespace mindspore::ops {
namespace {
std::vector<GeneralInferParam> prepare_params() {
  GeneralInferParamGenerator generator;
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 5, 6}, kNumberTypeInt8},
                    InferInfoParam{ShapeVector{2, 3, 5, 6}, kNumberTypeInt8},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 4}, kNumberTypeInt16},
                    InferInfoParam{ShapeVector{2, 3, 4}, kNumberTypeInt16},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 5}, kNumberTypeInt32},
                    InferInfoParam{ShapeVector{2, 3, 5}, kNumberTypeInt32},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3}, kNumberTypeInt64},
                    InferInfoParam{ShapeVector{2, 3}, kNumberTypeInt64},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3, 3}, kNumberTypeUInt8},
                    InferInfoParam{ShapeVector{2, 3, 3}, kNumberTypeUInt8},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, 3}, kNumberTypeFloat16},
                    InferInfoParam{ShapeVector{2, 3}, kNumberTypeFloat16},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{2, -1}, kNumberTypeFloat32},
                    InferInfoParam{ShapeVector{2, -1}, kNumberTypeFloat32},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat64},
                    InferInfoParam{ShapeVector{-1, -1}, kNumberTypeFloat64},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{-2}, kNumberTypeBFloat16},
                    InferInfoParam{ShapeVector{-2}, kNumberTypeBFloat16},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-05)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1e-08)},
                    InferInfoParam{ShapeVector{}, kNumberTypeBool, CreateScalar<bool>(false)}})
    .FeedExpectedOutput({{1}}, {kNumberTypeBool});
  return generator.Generate();
}
}  // namespace
INSTANTIATE_TEST_CASE_P(Allclose, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore::ops
