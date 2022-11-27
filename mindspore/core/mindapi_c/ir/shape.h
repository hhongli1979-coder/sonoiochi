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

#ifndef MINDSPORE_CORE_MINDAPI_C_IR_SHAPE_H_
#define MINDSPORE_CORE_MINDAPI_C_IR_SHAPE_H_

#include <stdlib.h>
#include "mindapi_c/base/macros.h"
#include "mindapi_c/base/types.h"
#include "mindapi_c/base/status.h"
#include "mindapi_c/ir/context.h"
#include "mindapi_c/ir/value.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *ShapeHandle;

/// \brief Get the actual shape value.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] shape The array which contains the shape value.
/// \param[in] dim The dimension number of shape, i.e., the rank of the array which own the shape.
///
/// \return The pointer handle of the Shape node.
MIND_C_API ShapeHandle MSShapeCreate(ResMgrHandle res_mgr, const __INT64_TYPE__ shape[], size_t dim);

/// \brief Get the actual shape value.
///
/// \param[in] shape_node The Shape node.
/// \param[in] error records Error code that indicate whether the functions executed sucessfully.
///
/// \return The dimension number of shape, i.e., the rank of the array which own the shape.
MIND_C_API size_t MSShapeGetDim(const ShapeHandle shape_node, STATUS *error);

/// \brief Get the actual shape value.
///
/// \param[in] shape_node The Shape node.
/// \param[in] shape The array to contain the shape value.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSShapeGetShape(const ShapeHandle shape_node, __INT64_TYPE__ shape[]);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_SHAPE_H_
