/**
* Copyright 2022 Huawei Technologies Co., Ltd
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

#include "backend/common/pass/insert_tensor_move_for_ref.h"
#include "include/common/utils/anfalgo.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace opt {
constexpr auto kNopNodeRealInputIndex = 1;

bool InsertTensorMoveForRef::Run(const FuncGraphPtr &graph) {
 MS_EXCEPTION_IF_NULL(graph);
 auto kernel_graph = std::dynamic_pointer_cast<session::KernelGraph>(graph);
 MS_EXCEPTION_IF_NULL(kernel_graph);

 auto context_ptr = MsContext::GetInstance();
 MS_EXCEPTION_IF_NULL(context_ptr);
 if (context_ptr->get_param<int>(MS_CTX_MEMORY_OPTIMIZE_LEVEL) == kOptimizeO0) {
   // not use somas
   return true;
 }

 // Need to insert TensorMove if the output of RefOp is GraphOutput
 auto outputs = common::AnfAlgo::GetAllOutputWithIndex(graph->output());
 for (const auto &out_pair : outputs) {
   if (kernel_graph->IsInRefOutputMap(out_pair)) {
     MS_LOG(WARNING) << out_pair.first->fullname_with_scope() << " " << out_pair.second;
     auto manager = graph->manager();
     MS_EXCEPTION_IF_NULL(manager);
     auto &node_users = manager->node_users();
     auto iter = node_users.find(out_pair.first);
     if (iter == node_users.end()) {
       return true;
     }
     bool find = false;
     for (auto &item : iter->second) {
       MS_EXCEPTION_IF_NULL(item.first);
       auto next_node = item.first->cast<CNodePtr>();
       auto graph_outputs_pair =
         common::AnfAlgo::GetAllOutputIndexWithMakeTuple(graph->output(), {prim::kPrimTupleGetItem});
       for (auto output_pair : graph_outputs_pair) {
         while (AnfUtils::IsRealCNodeKernel(output_pair.first)) {
           auto output_kernel = output_pair.first;
           MS_EXCEPTION_IF_NULL(output_kernel);
           auto cnode = output_kernel->cast<CNodePtr>();
           // nop node
           if (common::AnfAlgo::IsNopNode(cnode)) {
             output_pair = common::AnfAlgo::VisitKernelWithReturnType(cnode->input(kNopNodeRealInputIndex), 0, true);
             continue;
           }
           break;
         }
         if (next_node == output_pair.first->cast<CNodePtr>()) {
           find = true;
           break;
         }
       }
       if (!find) {
         continue;
       }
       MS_LOG(WARNING) << "fuck " << next_node->fullname_with_scope();
       if (common::AnfAlgo::CheckPrimitiveType(next_node, prim::kPrimMakeTuple)) {
         auto input = common::AnfAlgo::GetInputNode(next_node, item.second);
         auto tensor_move = CreateTensorMoveOp(graph, input);
         auto kernel_info = std::make_shared<device::KernelInfo>();
         tensor_move->set_kernel_info(kernel_info);
         manager->SetEdge(next_node, SizeToInt(item.second) + 1, tensor_move);
       } else {
         // tuple get item
         auto tensor_move = CreateTensorMoveOp(graph, next_node);
         auto kernel_info = std::make_shared<device::KernelInfo>();
         tensor_move->set_kernel_info(kernel_info);
         (void)manager->Replace(next_node, tensor_move);
       }
     }
   }
 }
 return true;
}
}  // namespace opt
}  // namespace mindspore
