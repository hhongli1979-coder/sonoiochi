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
#include "tools/converter/parser/pytorch/pytorch_lstm_adjust.h"
#include "ops/lstm.h"
#include "src/common/utils.h"
#include "tools/lite_exporter/fetch_content.h"
#include "tools/common/tensor_util.h"
#include "utils/check_convert_utils.h"
#include "nnacl/op_base.h"
#include "ops/op_utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr size_t kTorchLstmInputSize = 3;
}  // namespace
bool TorchLstmAdjustPass::Run(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_MSG(func_graph != nullptr, false, "func_graph is nullptr.");
  auto node_list = TopoSort(func_graph->get_return());
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return false;
  }
  // reorder and adjust torch lstm inputs to conform onnx lstm input specification
  // new inputs are (input, weight input, weight hidden, bias, hidden state, cell state, project_weight)
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    if (CheckPrimitiveType(node, prim::kPrimLstm)) {
      auto lstm = node->cast<CNodePtr>();
      MS_CHECK_TRUE_RET(lstm != nullptr, false);
      auto lstm_prim = ops::GetOperator<ops::LSTM>(lstm->input(kAnfPrimitiveIndex));
      MS_CHECK_TRUE_RET(lstm != nullptr, false);

      auto bidirectional = lstm_prim->get_bidirectional();
      int64_t bidirectional_dim = bidirectional ? 2 : 1;
      MS_CHECK_TRUE_MSG(bidirectional == false, false,
                        "torch lstm adjust pass doesn't support bidirectional being true for now");

      MS_CHECK_TRUE_MSG(lstm->inputs().size() == kTorchLstmInputSize + 1, false, "torch lstm inputs size is not 3.");
      // unpack state tuple
      MS_CHECK_TRUE_MSG(CheckPrimitiveType(lstm->input(THIRD_INPUT), prim::kPrimMakeTuple), false,
                        "lstm's second input is not make tuple");
      auto state_tuple = lstm->input(THIRD_INPUT)->cast<CNodePtr>();
      auto hidden_state = state_tuple->input(SECOND_INPUT);
      auto cell_state = state_tuple->input(THIRD_INPUT);

      // unpack weight and bias tuple
      MS_CHECK_TRUE_MSG(CheckPrimitiveType(lstm->input(FOURTH_INPUT), prim::kPrimMakeTuple), false,
                        "lstm's third input is not make tuple");
      auto weight_tuple = lstm->input(FOURTH_INPUT)->cast<CNodePtr>();
      auto weight_input = weight_tuple->input(SECOND_INPUT)->cast<ParameterPtr>();
      auto weight_hidden = weight_tuple->input(THIRD_INPUT)->cast<ParameterPtr>();
      auto bias_input = weight_tuple->input(FOURTH_INPUT)->cast<ParameterPtr>();
      auto bias_hidden = weight_tuple->input(FIFTH_INPUT)->cast<ParameterPtr>();
      // process project weight
      bool has_project = false;
      ParameterPtr project_weight = nullptr;
      if (weight_tuple->size() >= 6) {
        has_project = true;
        project_weight = weight_tuple->input(SIXTH_INPUT)->cast<ParameterPtr>();
      }
      // default bidirectional false
      auto weight_input_tensor = weight_input->abstract()->BuildValue()->cast<tensor::TensorPtr>();
      auto input_weight_shape = weight_input_tensor->shape();
      input_weight_shape.insert(input_weight_shape.begin(), bidirectional_dim);
      weight_input_tensor->set_shape(input_weight_shape);
      weight_input->set_abstract(weight_input_tensor->ToAbstract());

      auto weight_hidden_tensor = weight_hidden->abstract()->BuildValue()->cast<tensor::TensorPtr>();
      auto hidden_weight_shape = weight_hidden_tensor->shape();
      hidden_weight_shape.insert(hidden_weight_shape.begin(), bidirectional_dim);
      weight_hidden_tensor->set_shape(hidden_weight_shape);
      weight_hidden->set_abstract(weight_hidden_tensor->ToAbstract());

      auto hidden_size = hidden_weight_shape.back();
      if (has_project) {
        auto project_weight_shape = project_weight->abstract()->BuildValue()->cast<tensor::TensorPtr>()->shape();
        hidden_size = project_weight_shape.back();
      }
      lstm_prim->set_hidden_size(hidden_size);

      ShapeVector bias_shape{1, 8 * hidden_size};

      auto bias_input_tensor = bias_input->abstract()->BuildValue()->cast<tensor::TensorPtr>();
      auto bias_hidden_tensor = bias_hidden->abstract()->BuildValue()->cast<tensor::TensorPtr>();
      // combine two bias tensor
      auto bias_input_data_type = bias_input_tensor->data_type();
      auto data_size = bidirectional_dim * 8 * hidden_size * mindspore::abstract::TypeIdSize(bias_input_data_type);
      auto combined_buffer = reinterpret_cast<char *>(malloc(data_size));
      if (combined_buffer == nullptr) {
        MS_LOG(ERROR) << "malloc lstm bias buffer failed!";
        return false;
      }

      memcpy(combined_buffer, bias_input_tensor->data_c(), data_size / 2);
      memcpy(combined_buffer + data_size / 2, bias_hidden_tensor->data_c(), data_size / 2);

      auto tensor_info = lite::CreateTensorInfo(combined_buffer, data_size, bias_shape, bias_input_data_type);
      auto bias_parameter = opt::BuildParameterNode(func_graph, tensor_info, lstm->fullname_with_scope() + "_B");

      std::vector<AnfNodePtr> op_inputs{lstm->input(kAnfPrimitiveIndex),
                                        lstm->input(SECOND_INPUT),
                                        weight_input,
                                        weight_hidden,
                                        bias_parameter,
                                        hidden_state,
                                        cell_state};
      if (has_project) {
        auto proj_tensor = project_weight->abstract()->BuildValue()->cast<tensor::TensorPtr>();
        auto proj_shape = proj_tensor->shape();
        proj_shape.insert(proj_shape.begin(), bidirectional_dim);
        proj_tensor->set_shape(proj_shape);
        project_weight->set_abstract(proj_tensor->ToAbstract());
        op_inputs.emplace_back(project_weight);
      }
      //      auto adjusted_lstm = func_graph->NewCNode(op_inputs);
      //      MS_CHECK_TRUE_RET(adjusted_lstm != nullptr, false);
      //      adjusted_lstm->set_abstract(lstm->abstract()->Clone());
      //      auto ret = manager->Replace(lstm, adjusted_lstm);
      //      if (!ret) {
      //        MS_LOG(ERROR) << "Replace old lstm to new lstm failed.";
      //        return false;
      //      }
      lstm->set_inputs(op_inputs);
    }
  }
  return true;
}
}  // namespace opt
}  // namespace mindspore
