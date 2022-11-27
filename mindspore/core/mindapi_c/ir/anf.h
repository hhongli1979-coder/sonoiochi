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

#ifndef MINDSPORE_CORE_MINDAPI_C_IR_ANF_H_
#define MINDSPORE_CORE_MINDAPI_C_IR_ANF_H_

#include <stdlib.h>
#include "mindapi_c/base/macros.h"
#include "mindapi_c/base/types.h"
#include "mindapi_c/base/status.h"
#include "mindapi_c/ir/context.h"
#include "mindapi_c/ir/value.h"
#include "mindapi_c/ir/abstract.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *ParameterHandle;
typedef void *ValueNodeHandle;
typedef void *CNodeHandle;
typedef void *AnfNodeHandle;
typedef void *PrimitiveHandle;

/// \brief Obtain the inferred abstract value of this AnfNode.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] anf_node The Anf node.
///
/// \return The inferred abstract value.
MIND_C_API AbstractBaseHandle MSAnfNodeGetAbstract(ResMgrHandle res_mgr, const AnfNodeHandle anf_node);

/// \brief Set the abstract value of this AnfNode.
///
/// \param[in] anf_node The Anf node.
/// \param[in] abs New abstract value.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSAnfNodeSetAbstract(AnfNodeHandle anf_node, const AbstractBaseHandle abs);

MIND_C_API STATUS MSParameterGetName(const ParameterHandle parameter, char *str_buf, size_t buf_size);

MIND_C_API STATUS MSParameterSetName(ParameterHandle parameter, const char *name);

MIND_C_API ParameterHandle MSParameterGetAbstract(ResMgrHandle res_mgr, const ParameterHandle parameter);

MIND_C_API STATUS MSParameterSetAbstract(ParameterHandle parameter, const AbstractBaseHandle abs);

MIND_C_API STATUS MSParameterSetDefaultParam(ParameterHandle parameter, const ValueHandle value);

MIND_C_API ValueNodeHandle MSValueNode(ResMgrHandle res_mgr, const Handle value);

MIND_C_API ParameterHandle MSValueNodeGetAbstract(ResMgrHandle res_mgr, const ValueNodeHandle value_node);

MIND_C_API STATUS MSValueNodeSetAbstract(ValueNodeHandle value_node, const AbstractBaseHandle abs);

MIND_C_API ValueHandle MSValueNodeGetValue(ResMgrHandle res_mgr, ValueNodeHandle value_node);

MIND_C_API AnfNodeHandle MSCNodeGetInput(ResMgrHandle res_mgr, const CNodeHandle cnode, size_t i);

MIND_C_API size_t MSCNodeGetInputsNum(const CNodeHandle cnode, STATUS *error);

MIND_C_API STATUS MSCNodeGetInputs(ResMgrHandle res_mgr, const CNodeHandle cnode, AnfNodeHandle inputs[]);

MIND_C_API ParameterHandle MSCNodeGetAbstract(ResMgrHandle res_mgr, const CNodeHandle cnode);

MIND_C_API STATUS MSCNodeSetAbstract(CNodeHandle cnode, const AbstractBaseHandle abs);

/// \brief Check whether the given node is a cnode with the given Primitive as the first input.
///
/// \param[in] node The given node to be checked.
/// \param[in] primitive The Primitive value, nullptr means match any Primitive.
/// \param[in] error records Error code that indicate whether the functions executed sucessfully.
///
/// \return True if the node is cnode and the first input is the given Primitive, false otherwise.
MIND_C_API bool IsCNodeWithPrimitive(AnfNodeHandle node, PrimitiveHandle primitive, STATUS *error);

/// \brief Check whether the given node is a ValueNode with the given Primitive.
///
/// \param[in] node The given node to be checked.
/// \param[in] primitive The Primitive value.
/// \param[in] error records Error code that indicate whether the functions executed sucessfully.
///
/// \return True if the given node is a ValueNode with the given Primitive, false otherwise.
MIND_C_API bool IsPrimitive(AnfNodeHandle node, PrimitiveHandle primitive, STATUS *error);

/// \brief Check if a node is a data node.
/// Some nodes may be used internally to pass some non-data states, those nodes are not data nodes.
///
/// \param[in] node The node to be checked.
/// \param[in] error records Error code that indicate whether the functions executed sucessfully.
///
/// \return True if the node is a data node, false otherwise.
MIND_C_API bool IsDataNode(AnfNodeHandle node, STATUS *error);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_ANF_H_
