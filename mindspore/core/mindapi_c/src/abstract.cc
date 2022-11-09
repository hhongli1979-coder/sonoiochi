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

#include "mindapi_c/ir/abstract.h"
#include "mindapi_c/src/helper.h"
#include "abstract/abstract_value.h"
#include "abstract/dshape.h"
#include "ir/dtype.h"

using TypeImpl = mindspore::Type;
using ValueImpl = mindspore::Value;
using ShapeImpl = mindspore::abstract::Shape;
using AbstractBaseImpl = mindspore::abstract::AbstractBase;
using AbstractTensorImpl = mindspore::abstract::AbstractTensor;

AbstractTensorHandle MSAbstractTensorCreate(ResMgrHandle res_mgr, TypeId type, const __INT64_TYPE__ shape[],
                                            size_t dims) {
  if (res_mgr == nullptr || shape == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [shape] are nullptr.";
    return nullptr;
  }
  ShapeVector shape_vec(shape, shape + dims);
  auto cxx_type = mindspore::TypeId(type);
  auto abs_tensor = std::make_shared<AbstractTensorImpl>(mindspore::TypeIdToType(cxx_type), shape_vec);
  return WrapSrcPtr(res_mgr, abs_tensor);
}

AbstractBaseHandle MSAbstractTensorGetElement(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor) {
  if (res_mgr == nullptr || abs_tensor == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [abs_tensor] are nullptr.";
    return nullptr;
  }
  auto src_abs_tensor = GetSrcPtr<AbstractTensorImpl>(abs_tensor);
  auto abstract = src_abs_tensor->element();
  return WrapSrcPtr(res_mgr, abstract);
}

STATUS MSAbstractTensorSetType(AbstractTensorHandle abs_tensor, const TypeHandle type) {
  if (abs_tensor == nullptr || type == nullptr) {
    MS_LOG(ERROR) << "Input Handle [abs_tensor] or [type] are nullptr.";
    return RET_NULL_PTR;
  }
  auto src_abs_tensor = GetSrcPtr<AbstractTensorImpl>(abs_tensor);
  auto src_type = GetSrcPtr<TypeImpl>(type);
  try {
    src_abs_tensor->set_type(src_type);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Abstract tensor set type failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS MSAbstractTensorSetValue(AbstractTensorHandle abs_tensor, const ValueHandle value) {
  if (abs_tensor == nullptr || value == nullptr) {
    MS_LOG(ERROR) << "Input Handle [abs_tensor] or [value] are nullptr.";
    return RET_NULL_PTR;
  }
  auto src_abs_tensor = GetSrcPtr<AbstractTensorImpl>(abs_tensor);
  auto src_value = GetSrcPtr<ValueImpl>(value);
  try {
    src_abs_tensor->set_value(src_value);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Abstract tensor set value failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}

STATUS MSAbstractTensorSetShape(AbstractTensorHandle abs_tensor, const ShapeHandle shape) {
  if (abs_tensor == nullptr || shape == nullptr) {
    MS_LOG(ERROR) << "Input Handle [abs_tensor] or [shape] are nullptr.";
    return RET_NULL_PTR;
  }
  auto src_abs_tensor = GetSrcPtr<AbstractTensorImpl>(abs_tensor);
  auto src_shape = GetSrcPtr<ShapeImpl>(shape);
  try {
    src_abs_tensor->set_shape(src_shape);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Abstract tensor set shape failed. Error info: " << e.what();
    return RET_ERROR;
  }
  return RET_OK;
}

TypeHandle MSAbstractTensorGetType(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor) {
  if (res_mgr == nullptr || abs_tensor == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [abs_tensor] are nullptr.";
    return nullptr;
  }
  auto src_abs_tensor = GetSrcPtr<AbstractTensorImpl>(abs_tensor);
  auto type = src_abs_tensor->BuildType();
  return WrapSrcPtr(res_mgr, type);
}

ValueHandle MSAbstractTensorGetValue(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor) {
  if (res_mgr == nullptr || abs_tensor == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [abs_tensor] are nullptr.";
    return nullptr;
  }
  auto src_abs_tensor = GetSrcPtr<AbstractTensorImpl>(abs_tensor);
  auto value = src_abs_tensor->BuildValue();
  return WrapSrcPtr(res_mgr, value);
}

ShapeHandle MSAbstractTensorGetShape(ResMgrHandle res_mgr, const AbstractTensorHandle abs_tensor) {
  if (res_mgr == nullptr || abs_tensor == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [abs_tensor] are nullptr.";
    return nullptr;
  }
  auto src_abs_tensor = GetSrcPtr<AbstractTensorImpl>(abs_tensor);
  auto shape = src_abs_tensor->GetShapeTrack();
  return WrapSrcPtr(res_mgr, shape);
}
