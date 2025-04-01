#include "ops/utils/general_infer_utils.h"

namespace mindspore::ops {
namespace {
std::vector<GeneralInferParam> prepare_params() {
  GeneralInferParamGenerator generator;
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(2.0)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(6.0)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(2.0)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(kNumberTypeInt64)}})
    .FeedExpectedOutput({{3}}, {kNumberTypeInt64});

  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1.0)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(5.5)},
                    InferInfoParam{ShapeVector{}, kNumberTypeFloat32, CreateScalar<float>(1.0)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(kNumberTypeFloat32)}})
    .FeedExpectedOutput({{5}}, {kNumberTypeFloat32});
  generator
    .FeedInputArgs({InferInfoParam{ShapeVector{}, kNumberTypeInt32, CreateScalar<float>(0)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt32, CreateScalar<float>(9)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt32, CreateScalar<float>(3)},
                    InferInfoParam{ShapeVector{}, kNumberTypeInt64, CreateScalar<int64_t>(kNumberTypeInt32)}})
    .FeedExpectedOutput({{4}}, {kNumberTypeInt32});
  return generator.Generate();
}
}  // namespace
INSTANTIATE_TEST_CASE_P(RangeExt, GeneralInferTest, testing::ValuesIn(prepare_params()));
}  // namespace mindspore::ops
