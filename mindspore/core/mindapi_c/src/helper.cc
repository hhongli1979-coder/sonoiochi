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

#include "mindapi_c/src/helper.h"

SrcPtrWrapper *WrapSrcPtr(ResMgrHandle res_mgr, mindspore::BasePtr src_ptr) {
  auto wrapper_ptr = new (std::nothrow) SrcPtrWrapper(src_ptr);
  if (wrapper_ptr == nullptr) {
    MS_LOG(ERROR) << "Failed to allocate Resoure Pointer Wrapper!";
    return nullptr;
  }
  auto res_mgr_ptr = reinterpret_cast<ResourceManager *>(res_mgr);
  res_mgr_ptr->StoreWrapperPtr(wrapper_ptr);
  return wrapper_ptr;
}