#include "ops/utils/general_infer_utils.h"

namespace mindspore::ops {
namespace {
std::vector<GeneralInferParam> prepare_params() {
  GeneralInferParamGenerator generator;
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(12)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(kNumberTypeFloat32)}})
    .FeedExpectedOutput({{12}}, {kNumberTypeFloat32});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(12)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(-1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(kNumberTypeFloat32)}})
    .FeedExpectedOutput({{12}}, {kNumberTypeFloat32});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeFloat64, CreateScalar<double>(1.5)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat64, CreateScalar<double>(13.4)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat64, CreateScalar<double>(1)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(kNumberTypeFloat64)}})
    .FeedExpectedOutput({{12}}, {kNumberTypeFloat64});
  return generator.Generate();
}
}  // namespace

INSTANTIATE_TEST_CASE_P(RangeExt, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore::ops
