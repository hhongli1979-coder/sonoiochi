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
#include "backend/graph_optimizer_test_framework.h"
#include "ops/sequence_ops.h"
#include "common/common_test.h"
#include "plugin/device/ascend/optimizer/mindir/sparse_softmax_cross_entropy_with_logits_unify_mindir.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/debug/anf_ir_dump.h"
#include "pre_activate/common/pattern_to_pattern_pass_utils.h"

namespace mindspore {
class AllToAllForGE : public UT::Common {
 public:
  AllToAllForGE() {}
};

/// Feature: A backend pass: AllToAllForGE
/// Description: Adapts AlltoAll node to GE prototype
///   let rank size is 4:
///                            I1 I2 I3 I4
///                            |  |  |  |
///                           [Reshape * 4]
///    I1 I2 I3 I4              \  |  |  / 
///    |  |  |  |                [ConcatD]
///    [AllToAll]      ->          |
///    |  |  |  |             [AllToAll(for GE)]
///    O1 O2 O3 O4                  |
///                              [SplitVD]
///                               / | | \ 
///                            [Reshape * 4]
///                             |  |  |  |
///                             O1 O2 O3 O4
/// Expectation: After pass, match dst pattern.
TEST_F(AllToAllForGE, test_all_to_all_for_ge) {
  test::ConstructGraph c;
  auto i1 = c.NewTensorInput("i1", kFloat, {2, 3});
  auto i2 = c.NewTensorInput("i2", kFloat, {2, 3});
  auto node = c.NewCNode("AlltoAll", {i1, i2}, {});
  c.SetOutput(node);
  test::RunPass(c.GetGraph(), {std::make_shared<opt::SparseSoftmaxCrossEntropyWithLogitsUnifyMindIR>()});
  opt::CheckPattern checker;
  checker.src_pattern_.AddVar("i1")
    .AddVar("i2")
    .AddVar("x3")
    .AddSeqVar("any")
    .AddCNode("reshape1", {std::make_shared<Primitive>("Reshape"), "i1"})
    .AddCNode("reshape2", {std::make_shared<Primitive>("Reshape"), "i2"})
    .AddCNode("concat", {std::make_shared<Primitive>("ConcatD"), "reshape1", "reshape2"})
    .AddCNode("alltoall", {std::make_shared<Primitive>("AlltoAll"), "concat"})
    .AddCNode("split", {std::make_shared<Primitive>("SplitVD"), "alltoall"})
    .AddCNode("reshape3", {std::make_shared<Primitive>("Reshape"), "split"})
    .AddCNode("reshape4", {std::make_shared<Primitive>("Reshape"), "split"})
    .AddCNode("maketuple", {std::make_shared<Primitive>("MakeTuple"), "reshape3", "reshape4"});
  EXPECT_TRUE(checker.build_pattern_map(c.GetGraph()->output()));
}
}  // namespace mindspore
