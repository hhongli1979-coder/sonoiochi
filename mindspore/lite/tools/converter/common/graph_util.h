/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_PREDICT_GRAPH_UTIL_H
#define MINDSPORE_PREDICT_GRAPH_UTIL_H

#include <cstdlib>
#include <unordered_map>
#include <unordered_set>

#include "mindspore/lite/tools/common/errorcode.h"
#include "mindspore/lite/schema/inner/anf_ir_generated.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/tools/common/graph_util.h"

namespace mindspore {
namespace lite {
using namespace schema;
using STATUS = int;
enum InsertPlace { kBefore, kAfter };

using NodeIter = std::vector<std::unique_ptr<CNodeT>>::iterator;

using OpDefCopyer = std::function<std::unique_ptr<CNodeT>(std::unique_ptr<CNodeT> &)>;

OpDefCopyer GetSimpleOpCopyer();

std::vector<size_t> GetInputNodeIdx(const MetaGraphT &subGraphDefT, const size_t &nodeIdx, int inputIndexIdx = -1);

std::vector<size_t> GetInputNodeIdx(const MetaGraphT &subGraphDefT, const CNodeT &node, int inputIndexIdx = -1);

std::vector<size_t> GetOutputNodeIdx(const MetaGraphT &subGraphDefT, const size_t &nodeIdx, int outputIndexIdx = -1);

std::vector<size_t> GetOutputNodeIdx(const MetaGraphT &subGraphDefT, const CNodeT &node, int outputIndexIdx = -1);

std::vector<size_t> GetLinkedPreIdx(const MetaGraphT &subGraphDefT, const size_t &tensorIdx);

std::vector<size_t> GetLinkedPostIdx(const MetaGraphT &subGraphDefT, const size_t &tensorIdx);

STATUS IsolateNode(MetaGraphT *subGraph, CNodeT *node);

STATUS IsolateOneWayNode(MetaGraphT *subGraph, size_t nodeIdx, bool removeTensor = true);

STATUS IsolateOneWayNode(GraphDefT *graph, size_t subGraphIdx, size_t nodeIdx, bool removeTensor = true);

STATUS IsolateOneWayNode(MetaGraphT *subGraph, CNodeT *node, bool removeTensor = true);

STATUS UpdateNodeIndex(CNodeT *node, uint32_t deleteIdx);

STATUS RemoveTensor(MetaGraphT *subGraph, std::vector<uint32_t> toDeleteTensorIdxes, bool forceDelete = false);

STATUS AddTensor2Node(MetaGraphT *subGraph, uint32_t nodeIdx, std::unique_ptr<TensorT> tensor,
                      InsertPlace place = kBefore);

STATUS ReplaceTensorOfNode(MetaGraphT *subGraph, uint32_t nodeIdx, uint32_t inTensorIdx,
                           std::unique_ptr<TensorT> tensor);

NodeIter InsertNode(std::unique_ptr<MetaGraphT> &subGraph, uint32_t existNodeIdx, InsertPlace place,
                    size_t inoutIndex, std::unique_ptr<CNodeT> toAddNode, STATUS &errorCode,
                    OpDefCopyer opDefCopyer = GetSimpleOpCopyer());

NodeIter InsertNode(std::unique_ptr<MetaGraphT> &subGraph, NodeIter existNodeIter, InsertPlace place,
                    size_t inoutIndexIdx, std::unique_ptr<CNodeT> toAddNode, STATUS &errorCode,
                    OpDefCopyer opDefCopyer = GetSimpleOpCopyer());

NodeIter InsertNodeBefore(std::unique_ptr<MetaGraphT> &subGraph, NodeIter existNodeIter, size_t inputIndexIdx,
                          std::unique_ptr<CNodeT> toAddNode, STATUS &errorCode, OpDefCopyer opDefCopyer);

NodeIter InsertNodeAfter(std::unique_ptr<MetaGraphT> &subGraph, NodeIter existNodeIter, size_t outputIndexIdx,
                         std::unique_ptr<CNodeT> toAddNode, STATUS &errorCode, OpDefCopyer opDefCopyer);

STATUS ValidateFileStr(const std::string &modelFile, std::string fileType);
std::string GetModelName(const std::string &modelFile);

class OpGraphT : public OpGraph<OpNode> {
public:
  OpGraphT() {}
  ~OpGraphT();
  static OpGraphT *Build(const MetaGraphT *subGraphDef);
private:
    int AddEdge(NODE_ID srcId, NODE_ID dstId);
    int AddEdge(const CNodeT *srcNodeDef, const std::vector<std::unique_ptr<mindspore::lite::CNodeT>> *nodeDefs);
};

}  // namespace predict
}  // namespace mindspore

#endif  // MINDSPORE_PREDICT_GRAPH_UTIL_H
