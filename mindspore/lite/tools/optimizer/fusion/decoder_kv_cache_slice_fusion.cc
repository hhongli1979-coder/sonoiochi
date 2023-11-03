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

#define USE_DEPRECATED_API
#include "tools/optimizer/fusion/decoder_kv_cache_slice_fusion.h"
#include <vector>
#include <memory>
#include "ops/array_ops.h"
#include "ops/math_ops.h"
#include "ops/lite_ops.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "nnacl/op_base.h"
#include "ops/op_utils.h"
#include "ops/nn_optimizer_ops.h"

namespace mindspore {
namespace opt {
int DecoderKVCacheSliceFusion::RemoveSliceOp(const AnfNodePtr &anf_node, const FuncGraphManagerPtr &manager,
                                             const CNodePtr &load_cnode) {
  MS_LOG(INFO) << "Start remove slice op.";
  if (!manager->Replace(anf_node, load_cnode)) {
    MS_LOG(ERROR) << "replace strided slice with load node";
    return RET_ERROR;
  }

  MS_LOG(INFO) << "add remove node ：" << anf_node->fullname_with_scope();
  (void)this->remove_cnode_.insert(anf_node);
  return RET_OK;
}

std::shared_ptr<mindspore::AnfNode> FindPrimCnode(const FuncGraphPtr &func_graph, CNodePtr &cnode,
                                                  const PrimitivePtr &primitive_type) {
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, nullptr);

  auto iter = manager->node_users().find(cnode);
  if (iter == manager->node_users().end()) {
    MS_LOG(ERROR) << "node has no output in manager";
    return nullptr;
  }
  auto output_list = iter->second;
  for (auto &out : output_list) {
    if (!utils::isa<CNodePtr>(out.first)) {
      continue;
    }
    auto out_node = out.first;
    if (CheckPrimitiveType(out_node, primitive_type)) {
      return out_node;
    }
  }
  return nullptr;
}

bool DecoderKVCacheSliceFusion::Run(const FuncGraphPtr &func_graph) {
  MS_LOG(INFO) << "decoder kv cache and slice fusion run start.";

  MS_ASSERT(func_graph != nullptr);
  auto manager = func_graph->manager();
  if (manager == nullptr) {
    manager = Manage(func_graph, true);
    func_graph->set_manager(manager);
  }
  MS_CHECK_TRUE_RET(manager != nullptr, false);
  auto node_list = TopoSort(func_graph->get_return());
  CNodePtr first_concat_cnode = nullptr;
  AnfNodePtr batch_valid_length = nullptr;
  for (auto &node : node_list) {
    MS_CHECK_TRUE_RET(node != nullptr, false);
    if (!utils::isa<CNode>(node)) {
      continue;
    }

    if (!CheckPrimitiveType(node, prim::kPrimDecoderKVCache)) {
      continue;
    }
    auto decoder_kv_cache_cnode = node->cast<CNodePtr>();
    MS_LOG(INFO) << "Find decoder kv cache node : " << decoder_kv_cache_cnode->fullname_with_scope();

    auto update_state_anf_node = FindPrimCnode(func_graph, decoder_kv_cache_cnode, prim::kPrimUpdateState);
    if (update_state_anf_node == nullptr) {
      continue;
    }
    auto update_state_cnode = update_state_anf_node->cast<CNodePtr>();
    MS_LOG(INFO) << "Find update state node : " << update_state_cnode->fullname_with_scope();

    auto load_anf_node = FindPrimCnode(func_graph, update_state_cnode, prim::kPrimLoad);
    if (load_anf_node == nullptr) {
      continue;
    }
    auto load_cnode = load_anf_node->cast<CNodePtr>();
    MS_LOG(INFO) << "Find load node : " << load_cnode->fullname_with_scope();

    auto strided_slice_anf_node = FindPrimCnode(func_graph, load_cnode, prim::kPrimStridedSlice);
    if (strided_slice_anf_node == nullptr) {
      continue;
    }
    auto strided_slice_cnode = load_anf_node->cast<CNodePtr>();
    MS_LOG(INFO) << "Find strided slice node : " << strided_slice_cnode->fullname_with_scope();

    auto status = this->RemoveSliceOp(strided_slice_anf_node, manager, load_cnode);
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "Failed to remove slice op";
      return false;
    }

    for (auto &drop_node : this->remove_cnode_) {
      MS_LOG(INFO) << "Drop node :" << drop_node->fullname_with_scope();
      func_graph->DropNode(drop_node);
    }
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
