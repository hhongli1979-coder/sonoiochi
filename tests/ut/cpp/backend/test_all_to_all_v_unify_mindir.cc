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
#include "common/graph_optimizer_test_framework.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "common/common_test.h"
#include "plugin/device/ascend/optimizer/mindir/all_to_all_v_unify_mindir.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/debug/anf_ir_dump.h"
#include "pre_activate/common/pattern_to_pattern_pass_utils.h"

namespace mindspore {
class AlltoAllVUnifyMindIR : public UT::Common {
 public:
  AlltoAllVUnifyMindIR() {}
};

/// Feature: A backend unify mindir pass: AlltoAllVUnifyMindIR
/// Description: Convert AlltoAll to Split+Concat+AllToAll+Split+Concat for kbk
/// Expectation: After optimize, match Split+Concat+AllToAll+Split+Concat.
TEST_F(AlltoAllVUnifyMindIR, test_all_to_all_v_unify_mindir) {
  test::ConstructGraph c;
  auto input1 = c.NewTensorInput("input", kFloat, {2, 2, 2048, 2048});
  auto input2 = c.NewTensorInput("input", kFloat, {2, 2, 2048, 2048});
  std::string group = "hccl_world_group";
  auto node = c.NewCNodeWithoutInfer("AlltoAllV", {input1, input2},
                                     {{kAttrSendRankIds, MakeValue(std::vector<int64_t>{0, 1})},
                                      {kAttrRecvRankIds, MakeValue(std::vector<int64_t>{0, 1})},
                                      {"group", MakeValue(group)},
                                      {kAttrNeedDropInput, MakeValue(False)}});
  c.SetOutput(node);
  test::RunPass(c.GetGraph(), {std::make_shared<opt::AlltoAllVUnifyMindIR>()});
  opt::CheckPattern checker;
  checker.src_pattern_.AddVar("input1")
    .AddVar("input2")
    .AddVar("flatten_shape1")
    .AddVar("flatten_shape2")
    .AddVar("reshape_shape1")
    .AddVar("reshape_shape2")
    .AddVar("concat_dim")
    .AddVar("split_dim")
    .AddVar("getitem_index1")
    .AddVar("getitem_index2")
    .AddCNode("reshape1", {std::make_shared<Primitive>("Reshape"), "input1", "flatten_shape1"})
    .AddCNode("reshape2", {std::make_shared<Primitive>("Reshape"), "input2", "flatten_shape2"})
    .AddCNode("maketuple1", {std::make_shared<Primitive>("MakeTuple"), "reshape1", "reshape2"})
    .AddCNode("concat", {std::make_shared<Primitive>("Concat"), "maketuple", "concat_dim"})
    .AddCNode("all_to_all_v", {std::make_shared<Primitive>("AlltoAllV"), "concat"})
    .AddCNode("split", {std::make_shared<Primitive>("SplitV"), "all_to_all_v"})
    .AddCNode("getitem1", {std::make_shared<Primitive>("TupleGetItem"), "split", "getitem_index1"})
    .AddCNode("getitem2", {std::make_shared<Primitive>("TupleGetItem"), "split", "getitem_index2"})
    .AddCNode("reshape3", {std::make_shared<Primitive>("Reshape"), "getitem1", "reshape_shape1"})
    .AddCNode("reshape4", {std::make_shared<Primitive>("Reshape"), "getitem2", "reshape_shape2"})
    .AddCNode("maketuple2", {std::make_shared<Primitive>("MakeTuple"), "reshape3", "reshape4"});
  EXPECT_TRUE(checker.build_pattern_map(c.GetGraph()->output()));
}
}  // namespace mindspore
