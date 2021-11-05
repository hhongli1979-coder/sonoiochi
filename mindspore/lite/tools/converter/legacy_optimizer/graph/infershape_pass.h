/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_PREDICT_INFERSHAPE_PASS_H
#define MINDSPORE_PREDICT_INFERSHAPE_PASS_H

#include <unordered_map>
#include <memory>
#include <vector>
#include <string>
#include <utility>
#include <queue>
#include "tools/common/graph_util.h"
#include "tools/converter/optimizer.h"
#include "tools/converter/converter_flags.h"

using mindspore::converter::kFmkTypeTf;
using mindspore::schema::TensorT;
namespace mindspore {
namespace lite {
struct InferTensor {
  std::vector<uint32_t> next_nodes_;
  std::vector<uint32_t> prev_nodes_;
  bool is_inferred_;
};

class InferShapePass : public GraphPass {
 public:
  explicit InferShapePass(converter::FmkType fmk_type) {}
  ~InferShapePass() override = default;
  STATUS Run(MetaGraphT *graph) override;

 private:
  struct SubGraphToInfer {
    uint64_t subgraph_index = 0;
    uint32_t inferred_times = 0;
    CNodeT *corresponding_partial_cnode = nullptr;
  };

  struct SubGraphToInferCmp {
    bool operator()(const SubGraphToInfer &u, const SubGraphToInfer &v) const {
      return u.subgraph_index > v.subgraph_index;
    }
  };

  int InitSearchTensor(const int64_t &subgraph_index, std::vector<uint32_t> *infer_node_indexes);
  void AddNextInferShapeNode(MetaGraphT *graph, std::vector<uint32_t> *infer_node_indexes,
                             std::vector<uint32_t> next_nodes_indexes, size_t index);
  void AddOutputNodes(std::vector<uint32_t> *infer_node_indexes, uint32_t infer_node_index);
  void ResetIncorrectTensorShape(MetaGraphT *graph);
  void AddPartialNodeToInfer(const CNodeT *partial_node);
  int AddSwitchNodeToInfer(const std::unique_ptr<CNodeT> &switch_node);
  int AddSwitchLayerNodeToInfer(const std::unique_ptr<CNodeT> &switch_layer_node);
  int InferCallNode(const std::unique_ptr<CNodeT> &call_node);
  int CopyPartialShapeToSubGraph(const CNodeT *partial_node);
  void RestoreSubGraphInput(const CNodeT *partial_node);
  void InitInferTensorInfo();

  int Infer(SubGraphToInfer *item);

  MetaGraphT *graph_ = nullptr;
  std::vector<InferTensor> tensors_ = {};
  std::queue<SubGraphToInfer *> q_{};
  std::queue<SubGraphToInfer *> to_do_{};
  std::unordered_map<uint64_t, SubGraphToInfer> recoder_{};
};
}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_PREDICT_INFERSHAPE_PASS_H
