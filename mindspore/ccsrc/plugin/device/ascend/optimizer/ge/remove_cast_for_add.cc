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
#include "plugin/device/ascend/optimizer/ge/remove_cast_for_add.h"
#include <memory>
#include <vector>
#include <string>
#include "mindspore/core/ops/array_ops.h"
#include "mindspore/core/ops/math_ops.h"
#include "include/common/utils/anfalgo.h"
#include "include/common/utils/utils.h"
#include "include/backend/anf_runtime_algorithm.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t selected_input_index = 1;
constexpr auto kCNode = "generic_cnode";
constexpr auto kCast16 = "cast_16";
constexpr auto kAdd32 = "add_fp32";
constexpr auto kVar16 = "bf16_fp16_var";
constexpr auto kAddWithoutCast = "add_without_cast";
constexpr auto kXs = "generic_seq_var";
constexpr auto kV = "generic_var";

}  // namespace
bool RemoveCastForAdd::CheckMatchedDAG(const PatternMap &, const FuncGraphPtr &graph, const AnfNodePtr &node) const {
  MS_EXCEPTION_IF_NULL(graph);
  MS_EXCEPTION_IF_NULL(node);
  return true;
}

AnfNodePtr SelectCastInput(const PatternMap &m, const AnfNodePtr &default_node) {
  MS_EXCEPTION_IF_NULL(default_node);
  const auto &cast_node = m.Get(kCast16);
  MS_EXCEPTION_IF_NULL(cast_node);
  auto cast_cnode = cast_node->cast<CNodePtr>();
  MS_EXCEPTION_IF_NULL(cast_cnode);
  const auto selected_input = cast_cnode->input(selected_input_index);
  return selected_input;
}

bool checking_type_16(const BaseRef &node) {
  if (utils::isa<AnfNodePtr>(node)) {
    AnfNodePtr anf_node = utils::cast<AnfNodePtr>(node);
    MS_EXCEPTION_IF_NULL(anf_node);
    CNodePtr cnode = anf_node->cast<CNodePtr>;
    if (cnode == nullptr) {
      return false;
    }
    auto data_type = cnode->Type();
    MS_EXCEPTION_IF_NULL(data_type);
    if (data_type->isa<TensorType>()) {
      data_type = data_type->cast<TensorTypePtr>()->element();
    }
    auto type_id = data_type->type_id();
    if (type_id == kNumberTypeFloat16 || type_id == kNumberTypeBFloat16) {
      return true;
    }
  }
  return false;
}

void RemoveCastForAdd::DefineSrcPattern(SrcPattern *src_pattern) {
  (void)(*src_pattern)
    .AddVar(kVar16, checking_type_16)
    .AddSeqVar(kXs)
    .AddVar(kV)
    .AddCNode(kCNode, {kV, kXs})
    .AddCNode(kCast16, {prim::kPrimCast, kVar16})  // checking the input[1] has type 16 and casting to FP32
    .AddCNode(kAdd32, {prim::kPrimAdd, kCNode, kCast16});
}

void RemoveCastForAdd::DefineDstPattern(DstPattern *dst_pattern) {
  (void)(*dst_pattern).AddCNode(kAddWithoutCast, {kV, kXs}, SelectCastInput);
}
}  // namespace opt
}  // namespace mindspore
