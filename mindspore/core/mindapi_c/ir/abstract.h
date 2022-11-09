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

#ifndef MINDSPORE_CORE_MINDAPI_C_IR_ABSTRACT_H_
#define MINDSPORE_CORE_MINDAPI_C_IR_ABSTRACT_H_

#include <stdlib.h>
#include "mindapi_c/base/macros.h"
#include "mindapi_c/base/types.h"
#include "mindapi_c/base/type_id.h"
#include "mindapi_c/base/status.h"
#include "mindapi_c/ir/context.h"
#include "mindapi_c/ir/value.h"
#include "mindapi_c/ir/shape.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void *AbstractBaseHandle;
typedef void *AbstractTensorHandle;
typedef void *ShapeHandle;
typedef void *TypeHandle;

/// \brief Create abstract tensor.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] type The type of abstract tensor.
/// \param[in] shape The shape of abstract tensor.
///
/// \return The pointer handle of the AbstractTensor.
MIND_C_API AbstractTensorHandle MSAbstractTensorCreate(ResMgrHandle res_mgr, TypeId type, const __INT64_TYPE__ shape[],
                                                       size_t dims);

/// \brief Get the element of abstract tensor.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] abs_tensor The abstract tensor pointer handle.
///
/// \return The pointer handle of the base abstract.
MIND_C_API AbstractBaseHandle MSAbstractTensorGetElement(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor);

/// \brief Set the type for this abstract.
///
/// \param[in] abs_tensor The abstract tensor pointer handle.
/// \param[in] type The type to be set.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSAbstractTensorSetType(AbstractTensorHandle abs_tensor, const TypeHandle type);

/// \brief Set the value for this abstract.
///
/// \param[in] abs_tensor The abstract tensor pointer handle.
/// \param[in] value The value to be set.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSAbstractTensorSetValue(AbstractTensorHandle abs_tensor, const ValueHandle value);

/// \brief Set the shape for this abstract.
///
/// \param[in] abs_tensor The abstract tensor pointer handle.
/// \param[in] shape The shape to be set.
///
/// \return Error code that indicate whether the functions executed sucessfully.
MIND_C_API STATUS MSAbstractTensorSetShape(AbstractTensorHandle abs_tensor, const ShapeHandle shape);

/// \brief Get the abstract type of this abstract.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] abs_tensor The abstract tensor pointer handle.
///
/// \return The pointer handle of the Type.
MIND_C_API TypeHandle MSAbstractTensorGetType(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor);

/// \brief Get the abstract value of this abstract.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] abs_tensor The abstract tensor pointer handle.
///
/// \return The pointer handle of the Value.
MIND_C_API ValueHandle MSAbstractTensorGetValue(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor);

/// \brief Get the abstract shape of this abstract.
///
/// \param[in] res_mgr Resource manager that saves the value node.
/// \param[in] abs_tensor The abstract tensor pointer handle.
///
/// \return The pointer handle of the Shape.
MIND_C_API ShapeHandle MSAbstractTensorGetShape(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor);

#ifdef __cplusplus
}
#endif
#endif  // MINDSPORE_CORE_MINDAPI_C_IR_ABSTRACT_H_
