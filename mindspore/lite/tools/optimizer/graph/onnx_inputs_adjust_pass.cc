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
#include "tools/optimizer/graph/onnx_inputs_adjust_pass.h"
#include <vector>
#include <string>
#include <functional>
#include <memory>
#include <algorithm>
#include "mindspore/lite/include/errorcode.h"
#include "tools/optimizer/graph/inputs_adjust_pass.h"

namespace mindspore::opt {
STATUS OnnxInputAdjustOpPass::ReplaceInt64ParameterNode(const FuncGraphPtr &func_graph,
                                                        const ParameterPtr &param_node) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(param_node != nullptr);
  if (param_node->abstract() == nullptr) {
    MS_LOG(ERROR) << "parameter node abstract is invalid.";
    return lite::RET_NULL_PTR;
  }
  auto abstract_tensor = param_node->abstract()->cast<abstract::AbstractTensorPtr>();
  if (abstract_tensor == nullptr) {
    MS_LOG(ERROR) << "param node has no abstract tensor.";
    return lite::RET_NULL_PTR;
  }
  if (abstract_tensor->element() == nullptr || abstract_tensor->element()->GetTypeTrack() == nullptr) {
    MS_LOG(ERROR) << "get typePtr failed.";
    return lite::RET_NULL_PTR;
  }
  if (abstract_tensor->element()->GetTypeTrack()->type_id() != kNumberTypeInt64) {
    MS_LOG(DEBUG) << "don't need to convert to int32.";
    return lite::RET_OK;
  }
  auto manager = func_graph->manager();
  MS_ASSERT(manager != nullptr);
  if (param_node->has_default()) {
    auto default_value = param_node->default_param();
    if (default_value == nullptr) {
      MS_LOG(ERROR) << "default data is nullptr.";
      return lite::RET_NULL_PTR;
    }
    auto param_value = default_value->cast<ParamValueLitePtr>();
    if (param_value == nullptr) {
      MS_LOG(ERROR) << "default data is not paramvaluelite.";
      return lite::RET_NULL_PTR;
    }
    auto param_node_new = BuildParameterNode(func_graph, param_node, param_value);
    manager->Replace(param_node, param_node_new);
  } else {
    // set graph input
    param_node->abstract()->set_type(TypeIdToType(kNumberTypeInt32));
  }
  return lite::RET_OK;
}

STATUS OnnxInputAdjustOpPass::AdjustPower(const CNodePtr &cnode) {
  MS_ASSERT(cnode != nullptr);
  if (!CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid.";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  if (cnode->inputs().size() != 3) {
    MS_LOG(ERROR) << "onnx power inputs is 2, but now is " << cnode->inputs().size() - 1;
    return lite::RET_ERROR;
  }
  auto pow_param = cnode->input(2)->cast<ParameterPtr>();
  if (pow_param == nullptr || !pow_param->has_default()) {
    MS_LOG(ERROR) << "pow is from other node, which hasn't been supported.";
    return lite::RET_NOT_SUPPORT;
  }
  auto pow_default = pow_param->default_param()->cast<ParamValueLitePtr>();
  if (pow_default == nullptr) {
    MS_LOG(ERROR) << "pow is not a paramValueLite.";
    return lite::RET_NULL_PTR;
  }
  if (std::accumulate(pow_default->tensor_shape().begin(), pow_default->tensor_shape().end(), 1,
                      std::multiplies<int>()) != 1) {
    MS_LOG(ERROR) << "the pow element num is bigger than 1, which don't support now.";
    return lite::RET_NOT_SUPPORT;
  }
  if (pow_default->tensor_addr() == nullptr) {
    MS_LOG(ERROR) << "power's attr pow can't be obtained.";
    return lite::RET_INVALID_OP_ATTR;
  }
  auto primitive_c = GetValueNode<std::shared_ptr<lite::PrimitiveC>>(cnode->input(0));
  if (primitive_c == nullptr || primitive_c->primitiveT() == nullptr ||
      primitive_c->primitiveT()->value.value == nullptr) {
    MS_LOG(ERROR) << "get primitive_c failed.";
    return lite::RET_NULL_PTR;
  }
  reinterpret_cast<schema::PowerT *>(primitive_c->primitiveT()->value.value)->power =
    *reinterpret_cast<float *>(pow_default->tensor_addr());
  auto inputs = cnode->inputs();
  inputs.pop_back();
  cnode->set_inputs(inputs);
  return lite::RET_OK;
}

STATUS OnnxInputAdjustOpPass::AdjustConvOrDeConv(const CNodePtr &cnode) {
  MS_ASSERT(cnode != nullptr);
  if (!CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid.";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  auto type = opt::GetCNodeType(cnode);
  if (type != schema::PrimitiveType_Conv2D && type != schema::PrimitiveType_DeConv2D) {
    MS_LOG(DEBUG) << "node is not conv2d and deconv2d.";
    return lite::RET_NO_CHANGE;
  }
  if (cnode->inputs().size() < 3) {
    MS_LOG(ERROR) << "conv2d or deconv2d's input size is error, which is " << cnode->inputs().size() - 1;
    return lite::RET_ERROR;
  }
  auto weight_param_node = cnode->input(2)->cast<ParameterPtr>();
  if (weight_param_node == nullptr || !weight_param_node->has_default()) {
    MS_LOG(INFO) << "weight tensor is not const tensor, which hasn't been supported.";
    return lite::RET_NOT_SUPPORT;
  }
  auto weight_param_value = weight_param_node->default_param()->cast<ParamValueLitePtr>();
  if (weight_param_value == nullptr) {
    MS_LOG(ERROR) << "weight is not a paramValueLite.";
    return lite::RET_ERROR;
  }
  auto primitive_c = GetValueNode<std::shared_ptr<lite::PrimitiveC>>(cnode->input(0));
  if (primitive_c == nullptr || primitive_c->primitiveT() == nullptr ||
      primitive_c->primitiveT()->value.value == nullptr) {
    MS_LOG(ERROR) << "get primitive_c failed.";
    return lite::RET_NULL_PTR;
  }
  if (type == schema::PrimitiveType_Conv2D) {
    weight_param_value->set_format(reinterpret_cast<schema::Conv2DT *>(primitive_c->primitiveT()->value.value)->format);
  } else {
    weight_param_value->set_format(
      reinterpret_cast<schema::DeConv2DT *>(primitive_c->primitiveT()->value.value)->format);
  }
  return lite::RET_OK;
}

STATUS OnnxInputAdjustOpPass::AdjustTile(const CNodePtr &cnode) {
  MS_ASSERT(cnode != nullptr);
  if (!CheckInputs(cnode)) {
    MS_LOG(ERROR) << "input is invalid.";
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  if (cnode->inputs().size() != 3) {
    MS_LOG(ERROR) << "x tile input size should be 2, now is " << cnode->inputs().size() - 1;
    return lite::RET_INPUT_TENSOR_ERROR;
  }
  auto multiples_node = cnode->input(2)->cast<ParameterPtr>();
  if (multiples_node == nullptr || !multiples_node->has_default()) {
    MS_LOG(INFO) << "multiples tensor is not const tensor, which hasn't been supported.";
    return lite::RET_NOT_SUPPORT;
  }
  auto multiples_param_value = multiples_node->cast<ParamValueLitePtr>();
  if (multiples_param_value == nullptr) {
    MS_LOG(ERROR) << "weight is not a paramValueLite.";
    return lite::RET_ERROR;
  }
  size_t dims_size = multiples_param_value->tensor_size() / sizeof(int);
  if (dims_size == 0) {
    MS_LOG(INFO) << "multiples tensor is not const tensor, which hasn't been supported.";
    return lite::RET_NOT_SUPPORT;
  }
  std::vector<int> multiples(dims_size, 0);
  if (memcpy_s(multiples.data(), dims_size * sizeof(int), multiples_param_value->tensor_addr(),
               dims_size * sizeof(int)) != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return lite::RET_ERROR;
  }
  std::vector<int> dims;
  for (size_t i = 0; i < dims_size; ++i) {
    dims.push_back(i);
  }
  auto primitive_c = GetValueNode<std::shared_ptr<lite::PrimitiveC>>(cnode->input(0));
  if (primitive_c == nullptr || primitive_c->primitiveT() == nullptr ||
      primitive_c->primitiveT()->value.value == nullptr) {
    MS_LOG(ERROR) << "get primitive_c failed.";
    return lite::RET_NULL_PTR;
  }
  // reinterpret_cast<schema::TileT *>(primitive_c->primitiveT()->value.value)->multiples = multiples;
  // reinterpret_cast<schema::TileT *>(primitive_c->primitiveT()->value.value)->dims = dims;
  return lite::RET_OK;
}

STATUS OnnxInputAdjustOpPass::AdjustCast(const CNodePtr &cnode) {
  MS_ASSERT(cnode != nullptr);
  auto node = cnode->input(0);
  MS_ASSERT(value_node != nullptr);
  auto value_node = node->cast<ValueNodePtr>();
  if (value_node == nullptr) {
    MS_LOG(ERROR) << "cnode input0 is not a valuenode.";
    return lite::RET_ERROR;
  }
  MS_ASSERT(value_node->value() != nullptr);
  auto primitive_c = value_node->value()->cast<PrimitiveCPtr>();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "cnode has no primitive_c.";
    return lite::RET_ERROR;
  }
  auto primitive = primitive_c->primitiveT();
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "cnode has no schema::primitive.";
    return lite::RET_ERROR;
  }
  if (primitive->value.type != schema::PrimitiveType_Cast) {
    MS_LOG(DEBUG) << "cnode is not cast node.";
    return RET_OK;
  }
  auto value = primitive->value.value;
  if (value == nullptr) {
    MS_LOG(ERROR) << "value is nullptr.";
    return lite::RET_ERROR;
  }
  // auto attr = reinterpret_cast<schema::CastT *>(value);
  // note: to_modify todo: modify
  //  if (attr->dstT == kNumberTypeInt64) {
  //    attr->dstT = kNumberTypeInt32;
  //  }
  return lite::RET_OK;
}

STATUS OnnxInputAdjustOpPass::ReplaceConstant(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(cnode != nullptr);
  if (cnode->inputs().size() < 1 || cnode->input(0) == nullptr) {
    MS_LOG(ERROR) << "constant cnode has no primitive.";
    return lite::RET_ERROR;
  }
  auto value_node = cnode->input(0)->cast<ValueNodePtr>();
  if (value_node == nullptr) {
    MS_LOG(ERROR) << "constant input0 is not valuenode.";
    return lite::RET_ERROR;
  }
  auto value_ptr = value_node->value();
  if (value_ptr == nullptr) {
    MS_LOG(ERROR) << "value node has no value.";
    return lite::RET_ERROR;
  }
  auto primitive_c = value_ptr->cast<PrimitiveCPtr>();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "value is not primitive_c.";
    return lite::RET_ERROR;
  }
  auto param_value = primitive_c->GetAttr("const_data");
  if (param_value == nullptr) {
    MS_LOG(ERROR) << "constant cnode has no data.";
    return lite::RET_ERROR;
  }
  auto param_value_lite = param_value->cast<ParamValueLitePtr>();
  if (param_value_lite == nullptr) {
    MS_LOG(ERROR) << "valueptr is not paramvalueliteptr.";
    return lite::RET_ERROR;
  }
  auto param_node = BuildParameterNode(func_graph, cnode, param_value_lite);
  if (param_node == nullptr) {
    MS_LOG(ERROR) << "convert constant to param node failed.";
    return lite::RET_ERROR;
  }
  auto manager = func_graph->manager();
  MS_ASSERT(manager != nullptr);
  manager->Replace(cnode, param_node);
  return lite::RET_OK;
}

STATUS OnnxInputAdjustOpPass::ReplaceTransposeWithGraphInput(const FuncGraphPtr &func_graph, const CNodePtr &cnode) {
  MS_ASSERT(func_graph != nullptr);
  MS_ASSERT(cnode != nullptr);
  if (cnode->inputs().size() != 2) {
    MS_LOG(ERROR) << "onnx transpose input size is 1, now is " << cnode->inputs().size() - 1;
    return lite::RET_ERROR;
  }
  auto anf_node = cnode->input(1);
  MS_ASSERT(anf_node != nullptr);
  auto param_node = anf_node->cast<ParameterPtr>();
  if (param_node == nullptr || param_node->has_default()) {
    MS_LOG(DEBUG) << "input is not graph input";
    return lite::RET_OK;
  }
  MS_ASSERT(param_node->abstract() != nullptr && param_node->abstract()->GetShapeTrack() != nullptr);
  auto shape_ptr = param_node->abstract()->GetShapeTrack()->cast<abstract::ShapePtr>();
  if (shape_ptr == nullptr) {
    MS_LOG(ERROR) << "shape is nullptr.";
  }
  auto shape_vector = shape_ptr->shape();
  if (shape_vector.size() != 4) {
    MS_LOG(DEBUG) << "only adjust 4 dims graph input.";
    return lite::RET_OK;
  }
  auto prim_anf = cnode->input(0);
  if (prim_anf == nullptr || !utils::isa<ValueNodePtr>(prim_anf)) {
    MS_LOG(ERROR) << "cnode input0 is invalid.";
    return lite::RET_ERROR;
  }
  // auto value_node = prim_anf->cast<ValueNodePtr>();
  // MS_ASSERT(value_node->value() != nullptr);
  // auto prim = value_node->value()->cast<PrimitiveCPtr>();
  // MS_ASSERT(prim != nullptr && prim->primitiveT() != nullptr && prim->primitiveT()->value.value != nullptr);
  // auto attr = reinterpret_cast<schema::TransposeT *>(prim->primitiveT()->value.value);
  // note: to modify
  //  auto perm = attr->perm;
  // std::vector<int> transpose_attr;
  //  std::transform(perm.begin(), perm.end(), std::back_inserter(transpose_attr),
  //                 [](const int &val) { return val < 0 ? val + 4 : val; });
  // if (transpose_attr[0] == 0 && transpose_attr[1] == 3 && transpose_attr[2] == 1) {
  //   auto channel = shape_vector[3];
  //   shape_vector.pop_back();
  //   shape_vector.insert(shape_vector.begin() + 1, channel);
  //   param_node->abstract()->set_shape(std::make_shared<abstract::Shape>(shape_vector));
  //   auto manager = func_graph->manager();
  //   MS_ASSERT(manager != nullptr);
  //   manager->Replace(cnode, param_node);
  // }
  return lite::RET_OK;
}

bool OnnxInputAdjustOpPass::Run(const FuncGraphPtr &func_graph) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr.";
    return lite::RET_NULL_PTR;
  }
  auto node_list = TopoSort(func_graph->get_return());
  int status = RET_OK;
  for (auto &node : node_list) {
    if (utils::isa<ParameterPtr>(node)) {
      auto param_node = node->cast<ParameterPtr>();
      status = ReplaceInt64ParameterNode(func_graph, param_node);
      if (status != lite::RET_OK) {
        MS_LOG(ERROR) << "replace int64 param node failed.";
        return status;
      }
    }
    auto cnode = node->cast<CNodePtr>();
    if (cnode == nullptr) {
      MS_LOG(DEBUG) << "node is not cnode.";
      continue;
    }
    auto type = opt::GetCNodeType(node);
    if (type == schema::PrimitiveType_Power) {
      status = AdjustPower(cnode);
    } else if (type == schema::PrimitiveType_Conv2D || type == schema::PrimitiveType_DeConv2D) {
      status = AdjustConvOrDeConv(cnode);
    } else if (type == schema::PrimitiveType_Constant) {
      status = ReplaceConstant(func_graph, cnode);
    } else if (type == schema::PrimitiveType_Cast) {
      status = AdjustCast(cnode);
    } else if (type == schema::PrimitiveType_Transpose) {
      status = ReplaceTransposeWithGraphInput(func_graph, cnode);
    }
    if (status != lite::RET_OK && status != lite::RET_NO_CHANGE) {
      MS_LOG(ERROR) << "adjust input pass is failed.";
      return false;
    }
  }
  return true;
}
}  // namespace mindspore::opt
