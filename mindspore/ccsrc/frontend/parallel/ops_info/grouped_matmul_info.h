/**
 * Copyright 2019-2023 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_GROUPED_MATMUL_INFO_H_
#define MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_GROUPED_MATMUL_INFO_H_

#include <memory>
#include <string>
#include <vector>
#include "utils/hash_map.h"
#include "ir/value.h"
#include "frontend/parallel/ops_info/operator_info.h"
#include "frontend/parallel/graph_util/generate_graph.h"
#include "frontend/parallel/strategy.h"

namespace mindspore {
namespace parallel {
/*
 * parallel class for GroupedMatmul Primitive
 */
class GroupedMatmulInfo : public OperatorInfo {
 public:
  GroupedMatmulInfo(const std::string &name, const Shapes &inputs_shape, const Shapes &outputs_shape,
                    const PrimitiveAttrs &attrs)
      : OperatorInfo(name, inputs_shape, outputs_shape, attrs, std::make_shared<ActivationInfoCost>()) {}
  ~GroupedMatmulInfo() override = default;
  Status CheckStrategy(const StrategyPtr &strategy) override;
  std::vector<StrategyPtr> GenerateOpStrategies(int64_t stage_id) override { return {}; }
  Status SetCostUnderStrategy(const StrategyPtr &strategy) override { return SetCostUnderStrategyBase(strategy); }
  Status InferMirrorOpsByLayout();
  Status InferOperatorVectorValueForShapeValue(const TensorInfoBasePtr &tensor_info, const int64_t &input_idx,
                                               std::vector<OperatorVectorBasePtr> *mirror_ops_new,
                                               MirrorOps *mirror_ops, bool *group_is_empty);
  Status InferOperatorVectorListForShapeList(const TensorInfoBasePtr &tensor_info, const int64_t &input_idx,
                                             std::vector<OperatorVectorBasePtr> *mirror_ops_new, bool *group_is_empty);
  ReplaceGraphPtr replace_graph(const CNodePtr &cnode) override;

 protected:
  Status GetAttrs() override;
  Status InferDevMatrixShape() override;
  Status InferTensorMap() override;
  Status InferForwardCommunication() override;
  Status InferAsLossDivisor();
  void SetOptionalInputTensorMap(const size_t &index, size_t *valid_input_index);
  Status CheckInputLayout() override;
  Status CheckOutputLayout() override;
  Status InferOutputTensorInfo() override;
  Status InferForwardCommunicationByLayout() override;
  Status InferAsLossDivisorByLayout() override;

 private:
  TensorLayoutBasePtr InferOutputLayout();
  Status CheckNDTPInputLayout(const TensorLayout &x_in_layout, const TensorLayout &w_in_layout);
  AnfNodePtr ComputeForwardReduceScatterGraph(GenerateGraph *gen_g, const AnfNodePtr &matmul,
                                              const TensorLayout &input_layout, int64_t scatter_tensor_axis);
  AnfNodePtr ComputePreAllGatherGraph(const CNodePtr &cnode, GenerateGraph *gen_g,
                                      const std::vector<Group> &device_group_list, int64_t all_gather_tensor_axis,
                                      const AnfNodePtr &all_gather_node);
  AnfNodePtr GetInputOutputNodeForNDTP(const CNodePtr &cnode, const AnfNodePtr &matmul_actual_input_node,
                                       GenerateGraph *gen_g, std::vector<std::pair<AnfNodePtr, int64_t>> *input_nodes);
  void SetMatMulReplaceCommInputRecompute(AnfNodePtr *replace_comm_input_op, const CNodePtr &cnode);
  void SetReplaceOpCommRecompute(AnfNodePtr *replace_op, const CNodePtr &cnode);
  void SetCommOpAttrs(AnfNodePtr *comm_op, const AnfNodePtr &matmul);
  int64_t split_item_ = 3;
  int64_t group_type_ = -1;
  size_t mat_x_dimension_ = 0;
  size_t mat_w_dimension_ = 0;
  Shape origin_dev_matrix_shape_;
  TensorLayoutBasePtr output_infer_tensor_layout_list_;  // the infer layout of output
  bool enable_nd_tp_ = false;
  int64_t forward_reduce_scatter_axis_ = -1;
  int64_t ndtp_w_all_gather_axis_ = -1;
};
using GroupedMatmulInfoPtr = std::shared_ptr<GroupedMatmulInfo>;
}  // namespace parallel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_PARALLEL_OPS_INFO_GROUPED_MATMUL_INFO_H_
