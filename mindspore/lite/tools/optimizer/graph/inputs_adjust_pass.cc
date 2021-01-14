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
#include "tools/optimizer/graph/inputs_adjust_pass.h"
#include <vector>
#include <string>
#include <memory>
#include <functional>
#include "c_ops/primitive_c.h"

namespace mindspore::opt {
STATUS InputAdjustPass::AdjustOp(const FuncGraphPtr &func_graph, const CNodePtr &cnode, int input_num,
                                 const std::string &attr_name, int flag) {
  MS_ASSERT(cnode != nullptr);
  if (!CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid.";
    return lite::RET_INPUT_TENSOR_ERROR;
  }

  auto inputs = cnode->inputs();
  auto primitive_c = GetValueNode<std::shared_ptr<mindspore::PrimitiveC>>(cnode->input(0));
  if (static_cast<int>(inputs.size()) == input_num) {
    MS_LOG(INFO) << "supplement " << attr_name << " attr to input";
    auto value_ptr = primitive_c->GetAttr(attr_name);
    if (value_ptr != nullptr) {
      switch (flag) {
        case 1: {
          auto value_data = GetValue<int32_t>(value_ptr);
          auto param_node =
            BuildIntValueParameterNode(func_graph, value_data, cnode->fullname_with_scope() + "_" + attr_name);
          inputs.push_back(param_node);
          break;
        }
        case 2: {
          auto value_data = GetValue<std::vector<int32_t>>(value_ptr);
          auto param_node =
            BuildIntVecParameterNode(func_graph, value_data, cnode->fullname_with_scope() + "_" + attr_name);
          inputs.push_back(param_node);
          break;
        }
        case 3: {
          auto value_data = GetValue<std::vector<std::vector<int32_t>>>(value_ptr);
          auto param_node =
            BuildIntVec2DParameterNode(func_graph, value_data, cnode->fullname_with_scope() + "_" + attr_name);
          inputs.push_back(param_node);
          break;
        }
        default: {
          MS_LOG(ERROR) << "Error attr flag";
          return lite::RET_ERROR;
        }
      }
      cnode->set_inputs(inputs);
      primitive_c->EraseAttr(attr_name);
    } else {
      MS_LOG(ERROR) << "there is no attr :" << attr_name;
      return lite::RET_ERROR;
    }
  } else {
    MS_LOG(DEBUG) << "input size is:" << inputs.size() - 1;
    auto value_ptr = primitive_c->GetAttr(attr_name);
    if (value_ptr != nullptr) {
      primitive_c->EraseAttr(attr_name);
    }
  }
  return lite::RET_OK;
}

STATUS InputAdjustPass::AdjustStridedSlice(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(cnode != nullptr);
  if (!CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid.";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  if (cnode->inputs().size() == 2) {
    if (AdjustOp(func_graph, cnode, 3, "starts", true) != lite::RET_OK ||
        AdjustOp(func_graph, cnode, 4, "ends", true) != lite::RET_OK ||
        AdjustOp(func_graph, cnode, 5, "axes", true) != lite::RET_OK ||
        AdjustOp(func_graph, cnode, 6, "steps", true) != lite::RET_OK) {
      MS_LOG(ERROR) << "attr to input failed.";
      return lite::RET_ERROR;
    }
  } else if (cnode->inputs().size() <= 3) {
    MS_LOG(ERROR) << "onnx slice's input size need to be >2, now is " << cnode->inputs().size() - 1;
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  int size = 0;
  for (size_t i = 2; i < cnode->inputs().size(); ++i) {
    const auto &param_node = cnode->input(2)->cast<ParameterPtr>();
    if (param_node == nullptr || !param_node->has_default()) {
      continue;
    }
    const auto &default_data = param_node->default_param()->cast<ParamValueLitePtr>();
    if (default_data == nullptr) {
      MS_LOG(ERROR) << "this input is not a paramValueLite.";
      return lite::RET_ERROR;
    }
    auto shape = default_data->tensor_shape();
    size = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
    break;
  }
  auto inputs = cnode->inputs();
  switch (cnode->inputs().size()) {
    case 4: {
      std::vector<int32_t> axises;
      for (int i = 0; i < size; ++i) {
        axises.push_back(i);
      }
      auto new_param_node = BuildIntVecParameterNode(func_graph, axises, cnode->fullname_with_scope() + "_axises");
      if (new_param_node == nullptr) {
        MS_LOG(ERROR) << "new a parameter node failed.";
      }
      inputs.push_back(new_param_node);
    }
    case 5: {
      std::vector<int32_t> steps;
      for (int i = 0; i < size; ++i) {
        steps.push_back(1);
      }
      auto new_param_node = BuildIntVecParameterNode(func_graph, steps, cnode->fullname_with_scope() + "_steps");
      if (new_param_node == nullptr) {
        MS_LOG(ERROR) << "new a parameter node failed.";
      }
      inputs.push_back(new_param_node);
      break;
    }
    default:
      MS_LOG(DEBUG) << "no need to adjust.";
      return lite::RET_NO_CHANGE;
  }
  cnode->set_inputs(inputs);
  return lite::RET_OK;
}

bool InputAdjustPass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return lite::RET_NULL_PTR;
  }
  auto node_list = TopoSort(func_graph->get_return());
  STATUS status = lite::RET_OK;
  for (auto &node : node_list) {
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      MS_LOG(DEBUG) << "node is not cnode.";
      continue;
    }
    if (CheckPrimitiveType(node, prim::kPrimStridedSlice)) {
      MS_LOG(INFO) << "Adjust StridedSlice";
      status = AdjustStridedSlice(func_graph, cnode);
    } else if (CheckPrimitiveType(node, prim::kPrimTranspose)) {
      MS_LOG(INFO) << "Adjust Transpose";
      status = AdjustOp(func_graph, cnode, 2, "perm", 2);
    } else if (CheckPrimitiveType(node, prim::kPrimReshape)) {
      MS_LOG(INFO) << "Adjust Reshape";
      status = AdjustOp(func_graph, cnode, 2, "shape", 2);
    } else if (CheckPrimitiveType(node, prim::kPrimGather)) {
      MS_LOG(INFO) << "Adjust Gather";
      status = AdjustOp(func_graph, cnode, 3, "axis", 1);
    } else if (CheckPrimitiveType(node, prim::kPrimCast)) {
      MS_LOG(INFO) << "Adjust Cast";
      status = AdjustOp(func_graph, cnode, 2, "to", 1);
    } else if (CheckPrimitiveType(node, prim::kPrimTopKFusion)) {
      MS_LOG(INFO) << "Adjust TopKFusion";
      status = AdjustOp(func_graph, cnode, 2, "k", 1);
    } else if (CheckPrimitiveType(node, prim::kPrimExpandDims)) {
      MS_LOG(INFO) << "Adjust ExpandDims";
      status = AdjustOp(func_graph, cnode, 2, "dim", 1);
    } else if (CheckPrimitiveType(node, prim::kPrimTileFusion)) {
      MS_LOG(INFO) << "Adjust TileFusion";
      status = AdjustOp(func_graph, cnode, 2, "multiples", 2);
    } else if (CheckPrimitiveType(node, prim::kPrimReduceFusion)) {
      MS_LOG(INFO) << "Adjust ReduceFusion";
      status = AdjustOp(func_graph, cnode, 2, "axes", 2);
    } else if (CheckPrimitiveType(node, prim::kPrimSliceFusion)) {
      MS_LOG(INFO) << "Adjust SliceFusion";
      status = AdjustOp(func_graph, cnode, 2, "begin", 2) && AdjustOp(func_graph, cnode, 3, "size", 2);
    } else if (CheckPrimitiveType(node, prim::kPrimPadFusion)) {
      MS_LOG(INFO) << "Adjust PadFusion";
      status = AdjustOp(func_graph, cnode, 2, "paddings", 3);
    }
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "adjust input pass is failed.";
      return false;
    }
  }
  return true;
}
}  // namespace mindspore::opt
