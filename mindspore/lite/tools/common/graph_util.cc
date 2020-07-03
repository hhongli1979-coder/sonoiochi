/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include <fstream>
#include <sstream>
#include "mindspore/lite/tools/common/graph_util.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/tools/common/errorcode.h"

namespace mindspore {
namespace lite {
NODE_ID OpNode::ID() { return id; }

void OpNode::AddInEdge(NODE_ID nodeId) { inEdges.insert(nodeId); }

void OpNode::AddOutEdge(NODE_ID nodeId) { outEdges.insert(nodeId); }

std::unordered_set<NODE_ID> OpNode::GetAllInEdges() { return inEdges; }

std::unordered_set<NODE_ID> OpNode::GetAllOutEdges() { return outEdges; }

}  // namespace predict
}  // namespace mindspore
