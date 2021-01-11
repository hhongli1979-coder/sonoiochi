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
#include <algorithm>
#include <string>
#include <memory>
#include <functional>
#include "tools/optimizer/common/gllo_utils.h"
#include "c_ops/primitive_c.h"

namespace mindspore::opt {
bool CheckInputs(const CNodePtr &cnode) {
  if (cnode == nullptr) {
    MS_LOG(ERROR) << "cnode is nullptr.";
    return false;
  }
  if (std::any_of(cnode->inputs().begin(), cnode->inputs().end(),
                  [](const AnfNodePtr &anf_node) { return anf_node == nullptr; })) {
    MS_LOG(ERROR) << "input is nullptr.";
    return false;
  }
  return true;
}

ParameterPtr BuildParameterNode(const FuncGraphPtr &func_graph, const AnfNodePtr &node,
                                const ParamValueLitePtr &param_value) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(cnode != nullptr);
  MS_ASSERT(param_value != nullptr);
  auto param_node = func_graph->add_parameter();
  auto shape = param_value->tensor_shape();
  std::vector<int64_t> shape_vector;
  std::transform(shape.begin(), shape.end(), std::back_inserter(shape_vector),
                 [](const int &val) { return static_cast<int64_t>(val); });
  auto data_type = param_value->tensor_type() == kNumberTypeInt64 ? kNumberTypeInt32 : param_value->tensor_type();
  auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(TypeIdToType(data_type), shape_vector);
  param_node->set_abstract(abstract_tensor);
  if (utils::isa<CNodePtr>(node)) {
    param_node->set_name(node->cast<CNodePtr>()->fullname_with_scope());
  } else if (utils::isa<ParameterPtr>(node)) {
    param_node->set_name(node->cast<ParameterPtr>()->name());
  }
  ParamValueLitePtr param_value_new = std::make_shared<ParamValueLite>();
  param_value_new->set_format(param_value->format());
  param_value_new->set_tensor_shape(shape);
  size_t data_count = std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
  if (param_value->tensor_size() == 0) {
    if (param_value->tensor_type() == kNumberTypeInt64) {
      param_value_new->set_tensor_type(kNumberTypeInt32);
    }
    param_node->set_default_param(param_value_new);
    return param_node;
  }
  if (param_value->tensor_type() == kNumberTypeInt64) {
    param_value_new->set_tensor_type(kNumberTypeInt32);
    auto *tensor_data = new (std::nothrow) int[data_count];
    if (tensor_data == nullptr) {
      MS_LOG(ERROR) << "new data failed";
      return nullptr;
    }
    auto *origin_data = reinterpret_cast<int64_t *>(param_value->tensor_addr());
    for (size_t i = 0; i < data_count; ++i) {
      if (origin_data[i] > static_cast<int64_t>(INT32_MAX) || origin_data[i] < static_cast<int64_t>(INT32_MIN)) {
        MS_LOG(WARNING) << "int64 data " << origin_data[i] << "too big to fit into int32";
        tensor_data[i] = origin_data[i] > 0 ? INT32_MAX : INT32_MIN;
      } else {
        tensor_data[i] = static_cast<int>(origin_data[i]);
      }
    }
    param_value_new->SetTensorData(tensor_data, data_count * sizeof(int32_t));
  } else {
    param_value_new->set_tensor_type(param_value->tensor_type());
    char *tensor_data = new (std::nothrow) char[param_value->tensor_size()];
    if (tensor_data == nullptr) {
      MS_LOG(ERROR) << "new data failed";
      return nullptr;
    }
    if (memcpy_s(tensor_data, param_value->tensor_size(), param_value->tensor_addr(), param_value->tensor_size()) !=
        lite::RET_OK) {
      MS_LOG(ERROR) << "memcpy data failed.";
      delete[] tensor_data;
      return nullptr;
    }
    param_value_new->SetTensorData(tensor_data, param_value->tensor_size());
  }
  param_node->set_default_param(param_value_new);
  return param_node;
}

ParameterPtr BuildIntVectorParameterNode(const FuncGraphPtr &func_graph, const std::vector<int32_t> &data,
                                         const std::string &node_name) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(data.size() != 0);
  auto param_node = func_graph->add_parameter();

  auto type_ptr = TypeIdToType(kNumberTypeInt32);
  std::vector<int64_t> shape_vector{static_cast<int64_t>(data.size())};
  auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr, shape_vector);
  param_node->set_abstract(abstract_tensor);
  param_node->set_name(node_name);

  ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
  MS_ASSERT(param_value != nullptr);
  std::vector<int32_t> shape{static_cast<int32_t>(data.size())};
  param_value->set_tensor_shape(shape);
  param_value->set_tensor_type(kNumberTypeInt32);
  char *default_data = new (std::nothrow) char[data.size() * sizeof(int32_t)];
  if (memcpy_s(default_data, data.size() * sizeof(int32_t), data.data(), data.size() * sizeof(int32_t)) != EOK) {
    MS_LOG(ERROR) << "memcpy data failed.";
    delete[] default_data;
    return nullptr;
  }
  param_value->SetTensorData(default_data, data.size() * sizeof(int32_t));
  param_node->set_default_param(param_value);
  return param_node;
}

ParameterPtr BuildIntValueParameterNode(const FuncGraphPtr &func_graph, const int32_t &data,
                                        const std::string &node_name) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(data.size() != 0);
  auto param_node = func_graph->add_parameter();

  auto type_ptr = TypeIdToType(kNumberTypeInt32);
  auto abstract_tensor = std::make_shared<abstract::AbstractTensor>(type_ptr);
  param_node->set_abstract(abstract_tensor);
  param_node->set_name(node_name);

  ParamValueLitePtr param_value = std::make_shared<ParamValueLite>();
  MS_ASSERT(param_value != nullptr);
  param_value->set_tensor_shape({1});
  param_value->set_tensor_type(kNumberTypeInt32);

  char *default_data = new (std::nothrow) char[sizeof(int32_t)];
  *(reinterpret_cast<int32_t *>(default_data)) = data;
  param_value->SetTensorData(default_data, sizeof(int32_t));
  param_node->set_default_param(param_value);
  return param_node;
}

STATUS InputAdjustPass::AdjustOp(const FuncGraphPtr &func_graph, const CNodePtr &cnode, int input_num,
                                 const std::string &attr_name, bool is_vector) {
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
      if (is_vector) {
        auto value_data = GetValue<std::vector<int32_t>>(value_ptr);
        auto param_node =
          BuildIntVectorParameterNode(func_graph, value_data, cnode->fullname_with_scope() + "_" + attr_name);
        inputs.push_back(param_node);
      } else {
        auto value_data = GetValue<int32_t>(value_ptr);
        auto param_node =
          BuildIntValueParameterNode(func_graph, value_data, cnode->fullname_with_scope() + "_attr_name");
        inputs.push_back(param_node);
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
      auto new_param_node = BuildIntVectorParameterNode(func_graph, axises, cnode->fullname_with_scope() + "_axises");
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
      auto new_param_node = BuildIntVectorParameterNode(func_graph, steps, cnode->fullname_with_scope() + "_steps");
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
      status = AdjustOp(func_graph, cnode, 2, "perm", true);
    } else if (CheckPrimitiveType(node, prim::kPrimReshape)) {
      MS_LOG(INFO) << "Adjust Reshape";
      status = AdjustOp(func_graph, cnode, 2, "shape", true);
    } else if (CheckPrimitiveType(node, prim::kPrimGather)) {
      MS_LOG(INFO) << "Adjust Gather";
      status = AdjustOp(func_graph, cnode, 3, "axis", false);
    } else if (CheckPrimitiveType(node, prim::kPrimCast)) {
      MS_LOG(INFO) << "Adjust Cast";
      status = AdjustOp(func_graph, cnode, 2, "to", false);
    } else if (CheckPrimitiveType(node, prim::kPrimTopKFusion)) {
      MS_LOG(INFO) << "Adjust TopK";
      status = AdjustOp(func_graph, cnode, 2, "k", false);
    } else if (CheckPrimitiveType(node, prim::kPrimExpandDims)) {
      MS_LOG(INFO) << "Adjust ExpandDims";
      status = AdjustOp(func_graph, cnode, 2, "dim", false);
    } else if (CheckPrimitiveType(node, prim::kPrimTileFusion)) {
      MS_LOG(INFO) << "Adjust Tile";
      status = AdjustOp(func_graph, cnode, 2, "multiples", true);
    } else if (CheckPrimitiveType(node, prim::kPrimReduceFusion)) {
      MS_LOG(INFO) << "Adjust Reduce";
      status = AdjustOp(func_graph, cnode, 2, "axes", true);
    } else if (CheckPrimitiveType(node, prim::kPrimSliceFusion)) {
      MS_LOG(INFO) << "Adjust Slice";
      status = AdjustOp(func_graph, cnode, 2, "begin", true) && AdjustOp(func_graph, cnode, 3, "size", true);
    }
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "adjust input pass is failed.";
      return false;
    }
  }
  return true;
}
}  // namespace mindspore::opt
