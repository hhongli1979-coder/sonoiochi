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
#include <vector>
#include <string>
#include "ops/auto_generate/gen_lite_ops.h"
#include "ops/auto_generate/gen_ops_primitive.h"
#include "ops/array_ops.h"
#include "ops/lite_ops.h"
#include "ops/tuple_get_item.h"
#include "ops/make_tuple.h"
#include "tools/optimizer/graph/grouped_matmul_op_pass.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/optimizer/graph/lite_tensor_extractor.h"
#include "mindspore/core/abstract/ops/primitive_infer_map.h"
#include "mindspore/core/utils/anf_utils.h"
#include "mindspore/core/ops/math_ops.h"
#include "extendrt/utils/func_graph_utils.h"
#include "include/common/utils/anfalgo.h"
#include "include/backend/optimizer/helper.h"

namespace mindspore::opt {
#if !defined(_WIN32) && !defined(_WIN64)
STATUS GroupedMatmulOpPass::RunInsertSizeAttrPass(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager) {
  auto node_list = TopoSort(func_graph->get_return());
  auto status = lite::RET_OK;
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (CheckPrimitiveType(node, prim::kPrimGroupedMatmul)) {
      MS_LOG(INFO) << "Run GroupedMatmul op pass for grouped_matmul node " << node->fullname_with_scope();
      auto new_cnode = ConvertMakeTupleInputToPlantInputs(func_graph, node->cast<CNodePtr>());
      if (!new_cnode) {
        status = lite::RET_NO_CHANGE;
      } else {
        MS_LOG(INFO) << "GroupedMatmul op pass create new node: " << new_cnode->fullname_with_scope();
        if (!manager->Replace(node, new_cnode)) {
          MS_LOG(ERROR) << "GroupedMatmul op pass replace node " << node->fullname_with_scope() << " failed";
          return lite::RET_ERROR;
        }
      }
    }

    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "Failed to run add dynamic input size attr pass at cnode: " << node->fullname_with_scope();
      return lite::RET_ERROR;
    }
  }
  return lite::RET_OK;
}

bool GroupedMatmulOpPass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = func_graph->manager();
  MS_CHECK_TRUE_RET(manager != nullptr, false);
  auto status = RunInsertSizeAttrPass(func_graph, manager);
  MS_CHECK_TRUE_RET(status != lite::RET_ERROR, false);
  return true;
}
#else
bool GroupedMatmulOpPass::Run(const FuncGraphPtr &func_graph) { return true; }
#endif
}  // namespace mindspore::opt
