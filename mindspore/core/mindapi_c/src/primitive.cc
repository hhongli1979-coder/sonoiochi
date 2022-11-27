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

#include "mindapi_c/ir/primitive.h"
#include "mindapi_c/src/helper.h"
#include "ir/primitive.h"
#include "ir/value.h"

using PrimitiveImpl = mindspore::Primitive;
using ValueImpl = mindspore::Value;

PrimitiveHandle MSPrimitiveCreate(ResMgrHandle res_mgr, const char *name) {
  if (res_mgr == nullptr || name == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [name] are nullptr.";
    return nullptr;
  }
  auto prim_impl = std::make_shared<PrimitiveImpl>(name);
  return WrapSrcPtr(res_mgr, prim_impl);
}

STATUS MSPrimitiveGetName(const PrimitiveHandle primitive, char *str_buf, size_t buf_size) {
  if (primitive == nullptr || str_buf == nullptr) {
    MS_LOG(ERROR) << "Input Handle [primitive] or [str_buf] is nullptr.";
    return RET_NULL_PTR;
  }
  auto prim = GetSrcPtr<PrimitiveImpl>(primitive);
  auto name = prim->name();
  size_t valid_size = name.size() < buf_size - 1 ? name.size() : buf_size - 1;
  for (size_t i = 0; i < valid_size; i++) {
    str_buf[i] = name.c_str()[i];
  }
  str_buf[valid_size] = '\0';
  return RET_OK;
}

STATUS MSPrimitiveAddAttr(const PrimitiveHandle primitive, const char *name, const ValueHandle attribute) {
  if (primitive == nullptr || name == nullptr || attribute == nullptr) {
    MS_LOG(ERROR) << "Input Handle [primitive] or [name] or [attribute] are nullptr.";
    return RET_NULL_PTR;
  }
  auto prim = GetSrcPtr<PrimitiveImpl>(primitive);
  auto attr = GetSrcPtr<ValueImpl>(attribute);
  prim->set_attr(name, attr);
  return RET_OK;
}

STATUS MSPrimitiveEraseAttr(const PrimitiveHandle primitive, const char *name) {
  if (primitive == nullptr || name == nullptr) {
    MS_LOG(ERROR) << "Input Handle [primitive] or [name] are nullptr.";
    return RET_NULL_PTR;
  }
  auto prim = GetSrcPtr<PrimitiveImpl>(primitive);
  prim->EraseAttr(name);
  return RET_OK;
}

ValueHandle MSPrimitiveGetAttr(ResMgrHandle res_mgr, const PrimitiveHandle primitive, const char *name) {
  if (res_mgr == nullptr || primitive == nullptr || name == nullptr) {
    MS_LOG(ERROR) << "Input Handle [res_mgr] or [primitive] or [name] are nullptr.";
    return nullptr;
  }
  auto prim = GetSrcPtr<PrimitiveImpl>(primitive);
  auto attr = prim->GetAttr(name);
  return WrapSrcPtr(res_mgr, attr);
}

bool MSPrimitiveHasAttr(const PrimitiveHandle primitive, const char *name, STATUS *error) {
  if (primitive == nullptr || name == nullptr) {
    MS_LOG(ERROR) << "Input Handle [primitive] or [name] are nullptr.";
    *error = RET_NULL_PTR;
    return false;
  }
  auto prim = GetSrcPtr<PrimitiveImpl>(primitive);
  *error = RET_OK;
  return prim->HasAttr(name);
}
