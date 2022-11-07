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

#ifndef MINDSPORE_CORE_MINDAPI_C_IR_FUNC_GRAPH_H_
#define MINDSPORE_CORE_MINDAPI_C_IR_FUNC_GRAPH_H_

#include <stdbool.h>
#include <stdlib.h>
#include "mindapi_c/ir/anf.h"
#include "mindapi_c/base/macros.h"
#include "mindapi_c/base/status.h"
#include "mindapi_c/ir/context.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *GraphHandle;

typedef void *FuncGraphManagerHandle;

MIND_C_API GraphHandle MSFuncGraphCreate(ResMgrHandle res_mgr);

MIND_C_API ParameterHandle MSFuncGraphAddParameter(ResMgrHandle res_mgr, GraphHandle func_graph);

/// \brief create new CNode
/// \param[in] res_mgr Resource manager that saves the value node
/// \param[in] func_graph The given function graph pointer handle
/// \param[in] prim_inputs An array of primitive nodes
/// \param[in] inputs_num number of nodes in the array
/// \return The created CNode Handle
MIND_C_API CNodeHandle MSFuncGraphNewCNode(ResMgrHandle res_mgr, GraphHandle func_graph,
                                           const AnfNodeHandle prim_inputs[], size_t inputs_num);

MIND_C_API STATUS MSFuncGraphSetOutput(GraphHandle func_graph, const AnfNodeHandle value, bool force_new_ret);

MIND_C_API AnfNodeHandle MSFuncGraphGetOutput(ResMgrHandle res_mgr, const GraphHandle func_graph);

MIND_C_API size_t MSFuncGraphGetInputsNum(ResMgrHandle res_mgr, const GraphHandle func_graph, STATUS *error);

MIND_C_API STATUS MSFuncGraphGetInputs(ResMgrHandle res_mgr, const GraphHandle func_graph, AnfNodeHandle inputs[]);

/// \brief replace a node in a function graph
/// \param[in] func_graph The given function graph pointer handle
/// \param[in] old_node the noode needs to be replaced
/// \param[in] new_node the replace node
/// \return Error code that indicate whether the functions executed sucessfully
MIND_C_API STATUS MSFuncGraphReplace(GraphHandle func_graph, const AnfNodeHandle old_node,
                                     const AnfNodeHandle new_node);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_FUNC_GRAPH_H_
