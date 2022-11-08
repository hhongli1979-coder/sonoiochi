/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "mindapi_c/ir/anf.h"
#include "mindapi_c/src/helper.h"
#include "ir/anf.h"
#include "ir/primitive.h"
#include "abstract/abstract_value.h"

using ParameterImpl = mindspore::Parameter;
using ValueNodeImpl = mindspore::ValueNode;
using ValueImpl = mindspore::Value;
using AnfNodeImpl = mindspore::AnfNode;
using CNodeImpl = mindspore::CNode;
using PrimitiveImpl = mindspore::Primitive;
using AbstractBaseImpl = mindspore::abstract::AbstractBase;

AbstractBaseHandle MSAnfNodeGetAbstract(ResMgrHandle res_mgr, const AnfNodeHandle anf_node) {
  if (res_mgr == nullptr || anf_node == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [anf_node] are nullptr.";
    return nullptr;
  }
  auto src_anf_node = GetSrcPtr<AnfNodeImpl>(anf_node);
  auto abs = src_anf_node->abstract();
  return WrapSrcPtr(res_mgr, abs);
  return nullptr;
}

STATUS MSAnfNodeSetAbstract(AnfNodeHandle anf_node, const AbstractBaseHandle abs) {
  if (anf_node == nullptr || abs == nullptr) {
    MS_LOG(ERROR) << "Input Handle [anf_node] or [abs] are nullptr.";
    return RET_NULL_PTR;
  }
  auto src_anf_node = GetSrcPtr<AnfNodeImpl>(anf_node);
  auto src_abs = GetSrcPtr<AbstractBaseImpl>(abs);
  src_anf_node->set_abstract(src_abs);
  return RET_OK;
}

STATUS MSParameterGetName(const ParameterHandle parameter, char *str_buf, size_t buf_size) {
  if (parameter == nullptr || str_buf == nullptr) {
    MS_LOG(ERROR) << "Input Handle [parameter] or [str_buf] is nullptr.";
    return RET_NULL_PTR;
  }
  auto param = GetSrcPtr<ParameterImpl>(parameter);
  auto name = param->name();
  size_t valid_size = name.size() < buf_size - 1 ? name.size() : buf_size - 1;
  for (size_t i = 0; i < valid_size; i++) {
    str_buf[i] = name.c_str()[i];
  }
  str_buf[valid_size] = '\0';
  return RET_OK;
}

STATUS MSParameterSetName(ParameterHandle parameter, const char *name) {
  if (parameter == nullptr || name == nullptr) {
    MS_LOG(ERROR) << "Input Handle [parameter] or [name] are nullptr.";
    return RET_NULL_PTR;
  }
  auto param = GetSrcPtr<ParameterImpl>(parameter);
  param->set_name(name);
  return RET_OK;
}

AbstractBaseHandle MSParameterGetAbstract(ResMgrHandle res_mgr, const ParameterHandle parameter) {
  return MSAnfNodeGetAbstract(res_mgr, parameter);
}

STATUS MSParameterSetAbstract(ParameterHandle parameter, const AbstractBaseHandle abs) {
  return MSAnfNodeSetAbstract(parameter, abs);
}

STATUS MSParameterSetDefaultParam(ParameterHandle parameter, const ValueHandle value) {
  if (parameter == nullptr || value == nullptr) {
    MS_LOG(ERROR) << "Input Handle [parameter] or [value] are nullptr.";
    return RET_NULL_PTR;
  }
  auto param = GetSrcPtr<ParameterImpl>(parameter);
  auto val = GetSrcPtr<ValueImpl>(value);
  param->set_default_param(val);
  return RET_OK;
}

ValueNodeHandle MSValueNode(ResMgrHandle res_mgr, const Handle value) {
  if (res_mgr == nullptr || value == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [value] are nullptr.";
    return nullptr;
  }
  auto val = GetSrcPtr<ValueImpl>(value);
  auto value_node = std::make_shared<ValueNodeImpl>(val);
  return WrapSrcPtr(res_mgr, value_node);
}

AbstractBaseHandle MSValueNodeGetAbstract(ResMgrHandle res_mgr, const ValueNodeHandle value_node) {
  return MSAnfNodeGetAbstract(res_mgr, value_node);
}

STATUS MSValueNodeSetAbstract(ValueNodeHandle value_node, const AbstractBaseHandle abs) {
  return MSAnfNodeSetAbstract(value_node, abs);
}

ValueHandle MSValueNodeGetValue(ResMgrHandle res_mgr, ValueNodeHandle value_node) {
  if (res_mgr == nullptr || value_node == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [value_node] are nullptr.";
    return nullptr;
  }
  auto val_node = GetSrcPtr<ValueNodeImpl>(value_node);
  auto value = val_node->value();
  return WrapSrcPtr(res_mgr, value);
}

AnfNodeHandle MSCNodeGetInput(ResMgrHandle res_mgr, const CNodeHandle cnode, size_t i) {
  if (res_mgr == nullptr || cnode == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [cnode] are nullptr.";
    return nullptr;
  }
  auto src_cnode = GetSrcPtr<CNodeImpl>(cnode);
  mindspore::AnfNodePtr anf_node = nullptr;
  try {
    anf_node = src_cnode->input(i);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Get input from CNode failed. Error info: " << e.what();
    return nullptr;
  }
  return WrapSrcPtr(res_mgr, anf_node);
}

size_t MSCNodeGetInputsNum(const CNodeHandle cnode, STATUS *error) {
  if (cnode == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [func_graph] or [error] are nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  auto src_cnode = GetSrcPtr<CNodeImpl>(cnode);
  size_t input_num;
  try {
    input_num = src_cnode->inputs().size();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph get inputs number failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  *error = RET_OK;
  return input_num;
}

STATUS MSCNodeGetInputs(ResMgrHandle res_mgr, const CNodeHandle cnode, AnfNodeHandle inputs[]) {
  if (res_mgr == nullptr || cnode == nullptr || inputs == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [cnode] or [inputs] are nullptr.";
    return RET_NULL_PTR;
  }
  auto src_cnode = GetSrcPtr<CNodeImpl>(cnode);
  mindspore::AnfNodePtr anf_node = nullptr;
  try {
    auto cnode_inputs = src_cnode->inputs();
    auto inputs_num = cnode_inputs.size();
    for (size_t i = 0; i < inputs_num; i++) {
      inputs[i] = WrapSrcPtr(res_mgr, cnode_inputs[i]);
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Get inputs from CNode failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}

AbstractBaseHandle MSCNodeGetAbstract(ResMgrHandle res_mgr, const CNodeHandle cnode) {
  return MSAnfNodeGetAbstract(res_mgr, cnode);
}

STATUS MSCNodeSetAbstract(CNodeHandle cnode, const AbstractBaseHandle abs) { return MSAnfNodeSetAbstract(cnode, abs); }

bool IsCNodeWithPrimitive(AnfNodeHandle node, PrimitiveHandle primitive, STATUS *error) {
  if (node == nullptr || primitive == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [node] or [primitive] or [error] are nullptr.";
    *error = RET_NULL_PTR;
    return false;
  }
  auto anf_node = GetSrcPtr<AnfNodeImpl>(node);
  auto prim = GetSrcPtr<PrimitiveImpl>(primitive);
  bool ret = false;
  try {
    ret = mindspore::IsPrimitiveCNode(anf_node, prim);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Judge whether the Node is a CNode with Primitive failed. Error info: " << e.what();
    *error = RET_ERROR;
    return ret;
  }
  return ret;
}

bool IsPrimitive(AnfNodeHandle node, PrimitiveHandle primitive, STATUS *error) {
  if (node == nullptr || primitive == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [node] or [primitive] or [error] are nullptr.";
    *error = RET_NULL_PTR;
    return false;
  }
  auto anf_node = GetSrcPtr<AnfNodeImpl>(node);
  auto prim = GetSrcPtr<PrimitiveImpl>(primitive);
  bool ret = false;
  try {
    ret = mindspore::IsPrimitive(anf_node, prim);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Judge whether the Node is a Primitive Node failed. Error info: " << e.what();
    *error = RET_ERROR;
    return ret;
  }
  return ret;
}

bool IsDataNode(AnfNodeHandle node, STATUS *error) {
  if (node == nullptr || error == nullptr) {
    MS_LOG(ERROR) << "Input Handle [node] or [error] are nullptr.";
    *error = RET_NULL_PTR;
    return false;
  }
  auto anf_node = GetSrcPtr<AnfNodeImpl>(node);
  bool ret = false;
  try {
    // We assume that node with monad abstract is not a data node.
    ret = !mindspore::HasAbstractMonad(anf_node);
    *error = RET_OK;
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Judge whether the Node is a Node with data failed. Error info: " << e.what();
    *error = RET_ERROR;
    return ret;
  }
  return ret;
}
