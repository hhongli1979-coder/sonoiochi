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

#ifdef __cplusplus
extern "C" {
#endif

typedef void *ParameterHandle;
typedef void *ValueNodeHandle;
typedef void *CNodeHandle;
typedef void *AnfNodeHandle;
typedef void *PrimitiveHandle;
typedef void *AbstractBaseHandle;

MIND_C_API STATUS MSParameterSetName(ParameterHandle parameter, const char *name);

MIND_C_API STATUS MSParameterGetName(ParameterHandle parameter, char *str_buf, size_t buf_size);

MIND_C_API ValueNodeHandle MSValueNode(ResMgrHandle res_mgr, Handle value);

MIND_C_API STATUS MSAnfNodeSetAbstract(AnfNodeHandle anf_node, const AbstractBaseHandle abs);

MIND_C_API AbstractBaseHandle MSAnfNodeGetAbstract(ResMgrHandle res_mgr, AnfNodeHandle anf_node);

MIND_C_API AnfNodeHandle MSCNodeGetInput(ResMgrHandle res_mgr, CNodeHandle cnode, size_t i);

MIND_C_API STATUS MSCNodeGetInputs(ResMgrHandle res_mgr, CNodeHandle cnode, AnfNodeHandle inputs[]);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_ANF_H_
