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
#include <memory>
#include <gmock/gmock.h>
#include "backend/graph_optimizer_test_framework.h"
#include "common/common_test.h"
#include "plugin/device/ascend/hal/device/kernel_select_ascend.h"
#include "include/common/utils/anfalgo.h"
#include "mock/transform/acl_ir/op_api_convert.h"

namespace mindspore {
namespace device {
namespace ascend {

class TestKernelSelectAscend : public UT::Common {
 public:
  TestKernelSelectAscend() {}
};

TEST_F(TestKernelSelectAscend, TestIsEnableAclnn) {
  void *ptr = new int;
  START_MOCK(GetOpApiFunc)
  EXPECT_CALL(MOCK_OBJECT(GetOpApiFunc), GetOpApiFunc(_)).WillOnce(Return(ptr));
  test::ConstructGraph c;
  auto x = c.NewTensorInput("x", kFloat, {2, 3});
  auto y = c.NewTensorInput("y", kFloat, {2, 3});
  auto node = c.NewCNode("Custom", {x, y}, {{"reg_op_name", MakeValue("AddCustom")}});

  c.SetOutput(node);
  auto graph = c.GetGraph();
  ASSERT_TRUE(IsEnableAclnn(graph, node));
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore