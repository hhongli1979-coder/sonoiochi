/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_C_API_INCLUDE_DYNAMIC_GRAPH_H_
#define MINDSPORE_CCSRC_C_API_INCLUDE_DYNAMIC_GRAPH_H_

#include <stdbool.h>
#include <stdlib.h>
#include "c_api/include/node.h"
#include "c_api/base/macros.h"
#include "c_api/base/status.h"
#include "c_api/base/types.h"
#include "c_api/include/context.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct DynamicOpInfo {
  const char **attr_names;
  ValueHandle *attr_values;
  size_t attr_num;
  int64_t **output_shapes;
  size_t *output_dims;
  DataTypeC *output_dtypes;
} DynamicOpInfo;

/// \brief Creates an empty function graph.
///
/// \param[in] res_mgr Resource manager that saves allocated instance resources.
///
/// \return The created function graph.
MIND_C_API STATUS MSDynamicGraphNewOp(ResMgrHandle res_mgr, const char *op_type, TensorHandle const inputs[],
                                      size_t input_num, TensorHandle outputs[], size_t output_num,
                                      DynamicOpInfo extra_info);
#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CCSRC_C_API_INCLUDE_DYNAMIC_GRAPH_H_
