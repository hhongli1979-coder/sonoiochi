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

#ifndef MINDSPORE_CORE_MINDAPI_C_IMPL_HELPER_H_
#define MINDSPORE_CORE_MINDAPI_C_IMPL_HELPER_H_

#include <memory>
#include "mindapi/base/base.h"
#include "mindapi_c/ir/context.h"
#include "mindapi_c/src/resource_manager.h"

SrcPtrWrapper *WrapSrcPtr(ResMgrHandle res_mgr, mindspore::BasePtr src_ptr);

template <typename T>
std::shared_ptr<T> GetSrcPtr(Handle raw_ptr) {
  auto wrapper_ptr = reinterpret_cast<SrcPtrWrapper *>(raw_ptr);
  auto res_ptr = std::dynamic_pointer_cast<T>(wrapper_ptr->GetSrcPtr());
  return res_ptr;
}
#endif  // MINDSPORE_CORE_MINDAPI_C_IMPL_HELPER_H_
