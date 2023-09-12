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

#ifndef MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_UTILS_H_
#define MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_UTILS_H_

#include <map>
#include <tuple>
#include <utility>
#include <string>
#include <memory>
#include <vector>
#include "base/base.h"
#include "ir/value.h"
#include "ir/graph_utils.h"
#include "ir/func_graph.h"
#include "ops/framework_ops.h"
#include "ops/framework_op_name.h"
#include "include/common/utils/utils.h"
#include "include/backend/distributed/mode/inter_process_edge.h"

namespace mindspore {
namespace distributed {
// Set of AnfNodePtr.
using AnfNodePtrSet = std::set<AnfNodePtr>;

// Matrix consists of AnfNodes.
using AnfNodePtrMatrix = std::unordered_map<AnfNodePtr, AnfNodePtrSet>;

// Create a dummy value or parameter node just with value 1.0.
AnfNodePtr CreateDummyANode(const FuncGraphPtr &fg, bool is_parameter = false);

// Create a dummy value or parameter node with same type as origin node, while only gets shape [1];
AnfNodePtr CreateANodeByOriginType(const AnfNodePtr &origin_node);

// Create a dummy value or parameter node with same abstract as the origin node.
AnfNodePtr CreateANodeByOriginNode(const AnfNodePtr &origin_node, bool is_parameter = false);

// Create a node to replace origin node. New node must have the same shape and type as the original one so that no error
// will occur in the subsequent calculation process.
AnfNodePtr CreateReplacedNode(const FuncGraphPtr &func_graph, const AnfNodePtr &origin_output);

// Create depend node with input1 and input2.
AnfNodePtr CreateDependNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input1, const AnfNodePtr &input2);

// Create MakeTuple node with specified tuple inputs.
AnfNodePtr CreateMakeTupleNode(const FuncGraphPtr &func_graph, const AnfNodePtrList &tuple_inputs);

// Create P2P send and recv nodes.
CNodePtr CreateP2PSendNode(const FuncGraphPtr &func_graph, const SrcNodeInfo &single_src_info,
                           const DstNodeInfo &single_dst_info);
CNodePtr CreateP2PRecvNode(const FuncGraphPtr &func_graph, const SrcNodeInfo &single_src_info,
                           const DstNodeInfo &single_dst_info);

// Get the func_graph this call node calls.
FuncGraphPtr GetCallNodeFuncGraph(const CNodePtr &call_node);

// Filter out all nodes that depend on given hanging nodes and store the relationship to a matrix.
AnfNodePtrMatrix FilterDependencyToHangNodes(const FuncGraphSet &all_fgs, const AnfNodePtrMatrix &hanging_src_nodes);

// Reduce the depended node set to minimum dependency.
AnfNodePtrSet ReduceToMinDependNodeSet(const AnfNodePtrSet &depended_hanging_nodes,
                                       const AnfNodePtrMatrix &hanging_src_nodes);

// Depend two set/list of nodes.
void Depend(const AnfNodePtrSet &src_nodes, const AnfNodePtrList &dst_nodes);
}  // namespace distributed
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_DISTRIBUTED_GRAPH_UTILS_H_
