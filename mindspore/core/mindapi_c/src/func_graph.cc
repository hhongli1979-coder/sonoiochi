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
                                int nums_input) {
  if (res_mgr == nullptr || func_graph == nullptr || prim_inputs == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [func_graph] or [prim_inputs] are nullptrs.";
    return nullptr;
  }
  auto res_fg = GetSrcPtr<FuncGraphImpl>(func_graph);
  std::vector<AnfNodePtrImpl> prim_inputs_vec;
  for (int i = 0; i < nums_input; i++) {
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
