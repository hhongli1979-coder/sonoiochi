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

#ifndef MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_TOPK_INFO_H_
#define MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_TOPK_INFO_H_

#include <string>
#include <memory>
#include <vector>

#include "ir/value.h"
#include "frontend/parallel/auto_parallel/operator_costmodel.h"
#include "frontend/parallel/ops_info/operator_info.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "frontend/parallel/strategy.h"

namespace mindspore {
namespace parallel {
/*
 * Limitations: Last dimension can't be splited.
 */
class TopKInfo : public OperatorInfo {
 public:
  TopKInfo(const std::string &operator_name, const Shapes &inputs_shape, const Shapes &outputs_shape,
           const PrimitiveAttrs &attrs)
      : OperatorInfo(operator_name, inputs_shape, outputs_shape, attrs, std::make_shared<TopKCost>(false)) {}
  ~TopKInfo() override = default;

  Status Init(const StrategyPtr &strategy) override;
  Status InitForCostModel(const StrategyPtr &strategy) override;
  Status GenerateStrategies(int32_t) override;
  ReplaceGraphPtr replace_graph(const CNodePtr &cnode) override;
  Status SetCostUnderStrategy(const StrategyPtr &) override;

 protected:
  Status GetAttrs() override;
  Status CheckStrategy(const StrategyPtr &strategy) override;
  Status InferMirrorOps() override;
  Status InferForwardCommunication() override { return SUCCESS; }
  Status InferTensorInfo() override;
  Status InferDevMatrixShape() override;
  Status InferTensorMap() override;
  Status ComputeReplaceGraph(const CNodePtr &cnode);
  Status InferAsLossDivisor() override;
  Status InferIndexOffset();
  Status InferGroup();
  AnfNodePtr GatherTensors(GenerateGraph *gen_g, const AnfNodePtr &input_node);
  AnfNodePtr ReshapeTensor(GenerateGraph *gen_g, const AnfNodePtr &input_node, const std::vector<int32_t> &shape);
  AnfNodePtr GetIndexOutput(GenerateGraph *gen_g, const AnfNodePtr &index1, const AnfNodePtr &index2);
  mindspore::tensor::TensorPtr CreateRowTensor(int32_t k);

 private:
  int32_t parameter_k_;
  int64_t index_offset_;
  Group group_;
  bool sorted_;
};
}  // namespace parallel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_TOPK_INFO_H_
