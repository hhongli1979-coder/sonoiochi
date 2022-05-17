/**
 * Copyright 2022-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_INCLUDE_TRANSFORM_GRAPH_IR_ASCEND_DF_CONVERT_H_
#define MINDSPORE_CCSRC_INCLUDE_TRANSFORM_GRAPH_IR_ASCEND_DF_CONVERT_H_

#define DRAW_GE_GRAPH

#include <memory>
#include <string>
#include <vector>
#include "include/transform/graph_ir/convert.h"
#include "include/transform/graph_ir/ascend/df_graph_manager.h"
#include "include/transform/graph_ir/ascend/util.h"
#include "graph/operator_reg.h"
#include "external/ge/ge_api.h"
#include "graph/tensor.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "ops/core_ops.h"
#include "ops/hcom_ops.h"

namespace mindspore {
namespace transform {
class BaseOpAdapter;
using HcomBroadcast = ge::op::HcomBroadcast;
using std::make_shared;

class COMMON_EXPORT DfGraphConvertor : public GraphConvertor {
 public:
  explicit DfGraphConvertor(const AnfGraphPtr &anf_graph) : GraphConvertor(anf_graph) {
    MS_EXCEPTION_IF_NULL(anf_graph);
    compute_graph_ = make_shared<GraphGen<DfGraph>>(std::make_shared<DfGraph>(anf_graph_->ToString()));
    auto env_ge = mindspore::common::GetEnv("MS_ENABLE_GE");
    auto env_training = mindspore::common::GetEnv("MS_GE_TRAIN");
    if (env_ge == "1" && env_training == "1") {
      training_ = true;
    } else {
      training_ = anf_graph->has_flag("training");
    }

    MS_LOG(INFO) << "Create GraphConvertor with training: " << training_ << ", distribute: " << distribute_;
  }

  ~DfGraphConvertor() {}

  DfGraphConvertor &ConvertAllNode() override;
  DfGraphConvertor &BuildGraph() override;
  DfGraphConvertor &GenerateCheckpointGraph() override;
  DfGraphConvertor &GenerateBroadcastGraph(const TensorOrderMap &tensors) override;

  DfGraphConvertor &InitParam(const TensorOrderMap &tensors) override;
  void InitParamWithData(const TensorOrderMap &tensors);
  void SetupBroadcast(const std::shared_ptr<HcomBroadcast> &broadcast, const std::vector<GeTensorDesc> &broadcast_desc,
                      const DfGraphPtr &broadcast_graph, std::vector<ge::Operator> broadcast_input);
  void SetupParamInitSubGraph(const TensorOrderMap &tensors, std::vector<ge::Operator> *init_input);

 private:
  void SetOpControlInput(const AnfNodePtr &node) override;
  void UpdateOpDesc(AnfNodePtr node) override;
  void SetSubgraph(const AnfNodePtr &node) override;
  void UpdateTupleOutCache() override;
  BaseOpPtr ConvertValueNode(ValueNodePtr node) override;
  AnfNodePtr TransformConstOp(const CNodePtr &node, AnfNodePtr pred) override;
  void AddGraphConstInput(const BaseOpPtr &op);
  Status TryConvertValueNodeToMultiConst(const ValueNodePtr node) override;
  void GetCaseNodeInput(const CNodePtr node, const CNodePtr input_node);
  void TraceOutput(AnfNodePtr node) override;
  void TraceOutputFromParameter(const AnfNodePtr &anf_out);
  void TraceOutputFromTupleGetItem(const AnfNodePtr &anf_out);
  void ProcessSubgraph(const AnfNodePtr &node, const std::vector<AnfNodePtr> &inputs);
  void BuildSaveCheckpointGraph();
  void UpdateDataOpDesc(const AnfNodePtr &it, const OperatorPtr &op) const;
  void UpdateConstOpDesc(const AnfNodePtr &it, const OperatorPtr &op) const;
  bool IsSourceEdgeNode(const AnfNodePtr &node);
  bool IsControlEdgeNode(const AnfNodePtr &node);
  void AutoMonadSetInput(const AnfNodePtr &node) override;
  void ConvertReshape(const CNodePtr node) override;
  void ConvertConv2D(const CNodePtr node) override;
  OutHandler GetHandler(const AnfNodePtr &node);
  void InitLoopVar(std::vector<ge::Operator> *init_input);
  void SetDfGraph();
  void MakeDatasetHandler(const std::string &name, const size_t &input_idx, const AnfNodePtr &it);

  void ConvertWhileNode(const CNodePtr &node) override;
  void ConvertWhileBody(const AnfNodePtr &node);
  std::shared_ptr<std::vector<Operator>> GetWhileSubGraphInput();
  void BuildWhileSubGraph();
  void ConvertWhileCond(const AnfNodePtr &node);
  void ConvertWhileAfter(const AnfNodePtr &node);
  void BuildWhileAfterSubGraph();
  void GetCallNodeInputs(const CNodePtr &node) override;
  std::vector<Operator> GetWhileBodyOutputs();
  void SetWhileOutputHandle(const BaseOpPtr &prev_while_op);

  std::vector<OperatorPtr> init_ops_;
  mindspore::HashMap<OperatorPtr, std::shared_ptr<tensor::Tensor>> const_op_to_value_;
  std::vector<OperatorPtr> broadcast_ops_;
  BaseOpPtr dataset_iter_getnext_ = nullptr;
  mindspore::HashMap<size_t, OutHandler> while_const_input_index_;
  mindspore::HashMap<size_t, OutHandler> prev_while_const_input_index_;
  std::vector<OperatorPtr> graph_const_inputs_;
  size_t cur_while_node_out_size_ = 0;
  size_t prev_while_node_out_size_ = 0;
};
}  // namespace transform
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_INCLUDE_TRANSFORM_GRAPH_IR_ASCEND_df_CONVERT_H_
