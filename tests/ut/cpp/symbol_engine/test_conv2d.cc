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

#include "symbol_engine/symbolic_shape_test_utils.h"
#include "include/common/debug/anf_ir_dump.h"
#include "backend/graph_optimizer_test_framework.h"

namespace mindspore::symshape {
TEST_F(TestSymbolEngine, conv2d_samepad_1) {
  test::ConstructGraph cg;
  auto x = cg.NewTensorInput("x", kFloat32, {4, 3, -1, -1});
  auto w = cg.NewTensorInput("w", kFloat32, {1280, 3, 14, 14});
  auto node = cg.NewCNode("Conv2D", {x, w},
                          {{"kernel_size", MakeValue<ShapeVector>({14, 14})},
                           {"mode", MakeValue<int64_t>(1)},
                           {"out_channel", MakeValue<int64_t>(1280)},
                           {"pad", MakeValue<ShapeVector>({0, 0, 0, 0})},
                           {"pad_mode", MakeValue<int64_t>(1)},
                           {"format", MakeValue<std::string>("NCHW")},
                           {"groups", MakeValue<int64_t>(1)},
                           {"group", MakeValue<int64_t>(1)},
                           {"stride", MakeValue<ShapeVector>({1, 1, 14, 14})},
                           {"dilation", MakeValue<ShapeVector>({1, 1, 1, 1})}});
  helper_->InitSymbolEngine(cg.GetGraph());
  auto out_shape = helper_->BuildSymbolicShape(node);
  UT_CHECK_NULL(out_shape);
  ASSERT_TRUE(helper_->SupportInfer());
  cg.GetGraph()->set_output(node);
  DumpIR("conv2d_graphs.ir", cg.GetGraph(), true);
  ASSERT_EQ(*helper_->ConvertSymbolToShape(node), *node->abstract()->GetShape());
}

TEST_F(TestSymbolEngine, conv2d_samepad_2) {
  test::ConstructGraph cg;
  auto x = cg.NewTensorInput("x", kFloat32, {4, 3, -1, -1});
  auto w = cg.NewTensorInput("w", kFloat32, {1280, 3, 14, 14});
  auto node = cg.NewCNode("Conv2D", {x, w},
                          {{"kernel_size", MakeValue<ShapeVector>({14, 14})},
                           {"mode", MakeValue<int64_t>(1)},
                           {"out_channel", MakeValue<int64_t>(1280)},
                           {"pad", MakeValue<ShapeVector>({0, 0, 0, 0})},
                           {"pad_mode", MakeValue<int64_t>(1)},
                           {"format", MakeValue<std::string>("NCHW")},
                           {"groups", MakeValue<int64_t>(1)},
                           {"group", MakeValue<int64_t>(1)},
                           {"stride", MakeValue<ShapeVector>({1, 1, 14, 14})},
                           {"dilation", MakeValue<ShapeVector>({1, 1, 1, 1})}});
  helper_->InitSymbolEngine(cg.GetGraph());
  auto out_shape = helper_->BuildSymbolicShape(node);
  UT_CHECK_NULL(out_shape);
  ASSERT_TRUE(helper_->SupportInfer());
  cg.GetGraph()->set_output(node);
  DumpIR("conv2d_graphs.ir", cg.GetGraph(), true);
  ASSERT_EQ(*helper_->ConvertSymbolToShape(node), *node->abstract()->GetShape());
}
}  // namespace mindspore::symshape
