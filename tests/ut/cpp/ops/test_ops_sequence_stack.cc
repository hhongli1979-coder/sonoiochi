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
struct TestSequenceStackParams {
  std::vector<ShapeVector> shape_list;
  std::vector<TypePtr> type_list;
  int axis;
  ShapeVector out_shape;
  TypePtr out_type;
};

class TestSequenceStackDyn : public TestOps, public testing::WithParamInterface<TestSequenceStackParams> {};

TEST_P(TestSequenceStackDyn, sequence_stack_dyn_shape) {
  const auto &param = GetParam();
  AbstractBasePtrList list;
  for (int i = 0; i < param.shape_list.size(); i++) {
    auto x = std::make_shared<abstract::AbstractTensor>(param.type_list[i], param.shape_list[i]);
    list.push_back(x);
  }
  auto tuple = std::make_shared<abstract::AbstractTuple>(list);
  AbstractBasePtr input_v = tuple;
  auto prim = std::make_shared<Primitive>(kSequenceStackOpName);
  prim->set_attr("axis", MakeValue<int64_t>(static_cast<int64_t>(param.axis)));
  auto out_abstract = opt::CppInferShapeAndType(prim, {input_v});

  auto expect = std::make_shared<abstract::AbstractTensor>(param.out_type, param.out_shape);
  MS_LOG(ERROR) << "out_abstract=" << out_abstract->ToString();
  MS_LOG(ERROR) << "expect=" << expect->ToString();
  ASSERT_NE(out_abstract, nullptr);
  ASSERT_TRUE(*out_abstract == *expect);
}

INSTANTIATE_TEST_CASE_P(TestSequenceStackDyn, TestSequenceStackDyn,
                        testing::Values(
                        TestSequenceStackParams {{{-1, -1}, {-1, -1}}, {kFloat32, kFloat32}, 0, {2, -1, -1}, kFloat32}
                        ));
}  // namespace ops
}  // namespace mindspore
