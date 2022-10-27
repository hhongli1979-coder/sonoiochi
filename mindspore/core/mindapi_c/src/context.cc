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

#include "mindapi_c/ir/context.h"
#include "mindapi/ir/anf.h"
#include "mindapi_c/src/helper.h"
#include "ir/anf.h"
#include "mindapi_c/base/status.h"
#include "mindapi_c/src/resource_manager.h"

ResMgrHandle MSResourceManagerCreate() {
  auto res_mgr_ptr = new (std::nothrow) ResourceManager();
  if (res_mgr_ptr == nullptr) {
    MS_LOG(ERROR) << "Failed to allocate Resoure Manager!";
    return nullptr;
  }
  return res_mgr_ptr;
}

void MSResourceManagerDestroy(ResMgrHandle res_mgr) {
  auto res_mgr_ptr = reinterpret_cast<ResourceManager *>(res_mgr);
  delete res_mgr_ptr;
  res_mgr_ptr = nullptr;
  return;
}