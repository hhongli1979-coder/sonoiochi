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
#include <memory>
#include "common/common_test.h"
#include "ops/sequence_op_name.h"
#include "ir/dtype/type.h"
#include "abstract/dshape.h"
#include "utils/tensor_construct_utils.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "utils/ms_context.h"
#include "ops/test_ops.h"
#include "include/backend/optimizer/helper.h"

namespace mindspore {
namespace ops {
struct TestSequenceAddnParams {
  std::vector<int> v;
  int64_t out;
};

class TestSequenceAddnDyn : public TestOps, public testing::WithParamInterface<TestSequenceAddnParams> {};

TEST_P(TestSequenceAddnDyn, sequence_addn_dyn_shape) {
  const auto &param = GetParam();
  AbstractBasePtrList list;
  for (auto elem : param.v) {
    auto s_elem = std::make_shared<abstract::AbstractScalar>(static_cast<int64_t>(elem));
    list.push_back(s_elem);
  }
  auto tuple = std::make_shared<abstract::AbstractTuple>(list);
  tuple->CheckAndConvertToDynamicLenSequence();
  AbstractBasePtr input_v = tuple;
  auto prim = std::make_shared<Primitive>(kSequenceAddNOpName);
  auto out_abstract = opt::CppInferShapeAndType(prim, {input_v});
  auto expect = std::make_shared<abstract::AbstractScalar>(param.out);
  expect->set_value(kValueAny);
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestSequenceAddnDyn, TestSequenceAddnDyn,
                        testing::Values(TestSequenceAddnParams {std::vector<int> {1, 2, 3},
                                                                int64_t {6}
                                                               }));
}  // namespace ops
}  // namespace mindspore
