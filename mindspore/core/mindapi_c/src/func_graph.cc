/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include "mindapi_c/ir/func_graph.h"
#include "mindapi/ir/func_graph.h"
#include "mindapi_c/src/helper.h"
#include "base/base.h"
#include "ir/func_graph.h"

using FuncGraphImpl = mindspore::FuncGraph;
using AnfNodeImpl = mindspore::AnfNode;
using CNodeImpl = mindspore::CNode;
using PrimitiveImpl = mindspore::Primitive;
using AnfNodePtrImpl = mindspore::AnfNodePtr;
using FuncGraphManagerImpl = mindspore::FuncGraphManager;

GraphHandle MSFuncGraphCreate(ResMgrHandle res_mgr) {
  if (res_mgr == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] is nullptr.";
    return nullptr;
  }
  auto fg_impl = std::make_shared<FuncGraphImpl>();
  return WrapSrcPtr(res_mgr, fg_impl);
}

ParameterHandle MSFuncGraphAddParameter(ResMgrHandle res_mgr, GraphHandle func_graph) {
  if (res_mgr == nullptr || func_graph == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [func_graph] are nullptr.";
    return nullptr;
  }
  // convert input pointer from c format to C++ format
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  mindspore::ParameterPtr param = nullptr;
  try {
    param = res_fg->add_parameter();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph add parameter failed. Error info: " << e.what();
    return nullptr;
  }
  return WrapSrcPtr(res_mgr, param);
}

CNodeHandle MSFuncGraphNewCNode(ResMgrHandle res_mgr, GraphHandle func_graph, const AnfNodeHandle prim_inputs[],
                                size_t inputs_num) {
  if (res_mgr == nullptr || func_graph == nullptr || prim_inputs == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [func_graph] or [prim_inputs] are nullptrs.";
    return nullptr;
  }
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  std::vector<mindspore::AnfNodePtr> prim_inputs_vec;
  for (size_t i = 0; i < inputs_nums; i++) {
    prim_inputs_vec.push_back(GetSrcPtr<AnfNodeImpl>(prim_inputs[i]));
  }
  // try call the builtin NewCNode
  mindspore::CNodePtr cnode = nullptr;
  try {
    cnode = res_fg->NewCNode(prim_inputs_vec);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph create CNode failed. Error info: " << e.what();
    return nullptr;
  }
  return WrapSrcPtr(res_mgr, cnode);
}

STATUS MSFuncGraphSetOutput(GraphHandle func_graph, const AnfNodeHandle value, bool force_new_ret) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "Input GraphHandle [func_graph] is nullptr.";
    return RET_NULL_PTR;
  }
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  auto res_anfnode = GetSrcPtr<AnfNodeImpl>(value);
  try {
    res_fg->set_output(res_anfnode, force_new_ret);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph set output failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}

size_t MSFuncGraphGetInputsNum(ResMgrHandle res_mgr, const GraphHandle func_graph, STATUS *error) {
  if (res_mgr == nullptr || func_graph == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [func_graph] are nullptr.";
    *error = RET_NULL_PTR;
    return 0;
  }
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  size_t input_num;
  try {
    input_num = res_fg->get_inputs().size();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph get inputs number failed. Error info: " << e.what();
    *error = RET_ERROR;
    return 0;
  }
  *error = RET_OK;
  return input_num;
}

STATUS MSFuncGraphGetInputs(ResMgrHandle res_mgr, const GraphHandle func_graph, AnfNodeHandle inputs[]) {
  if (res_mgr == nullptr || func_graph == nullptr || inputs == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [func_graph] or [inputs] are nullptr.";
    return RET_ERROR;
  }
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  try {
    auto fg_inputs = res_fg->get_inputs();
    auto inputs_num = fg_inputs.size();
    for (size_t i = 0; i < inputs_num; i++) {
      inputs[i] = WrapSrcPtr(res_mgr, fg_inputs[i]);
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph get inputs failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}

AnfNodeHandle MSFuncGraphGetOutput(ResMgrHandle res_mgr, const GraphHandle func_graph) {
  if (res_mgr == nullptr || func_graph == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [func_graph] are nullptr.";
    return nullptr;
  }
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  mindspore::AnfNodePtr out_node = nullptr;
  try {
    out_node = res_fg->output();
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph get output failed. Error info: " << e.what();
    return nullptr;
  }
  return WrapSrcPtr(res_mgr, out_node);
}

STATUS MSFuncGraphReplace(GraphHandle func_graph, const AnfNodeHandle old_node, const AnfNodeHandle new_node) {
  if (func_graph == nullptr || old_node == nullptr || new_node == nullptr) {
    MS_LOG(ERROR) << "Input FuncGraphManagerHandle [func_graph] or [old_node] or [new_node] is nullptr.";
    return RET_NULL_PTR;
  }
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  auto manager_ptr = mindspore::Manage(res_fg, true);
  if (manager_ptr == nullptr) {
    MS_LOG(ERROR) << "Input FuncGraphManagerHandle [manager_ptr] is nullptr.";
  }
  auto res_old_anfnode = GetSrcPtr<AnfNodeImpl>(old_node);
  auto res_new_anfnode = GetSrcPtr<AnfNodeImpl>(new_node);
  try {
    manager_ptr->Replace(res_old_anfnode, res_new_anfnode);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "FuncGraph replace failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}
