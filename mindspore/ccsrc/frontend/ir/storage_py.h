/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_FRONTEND_IR_STORAGE_PY_H
#define MINDSPORE_CCSRC_FRONTEND_IR_STORAGE_PY_H

#include "frontend/ir/storage_base.h"
#include <string>
#include <memory>
#include <unordered_map>

namespace mindspore {
namespace hal {
class StoragePy {
 public:
  StoragePy() = default;
  explicit StoragePy(const StorageBasePtr &storage_base) : storage_base_(storage_base) {}
  ~StoragePy();

  uintptr_t DataPtr();
  void InplaceReSize(size_t size);
  size_t NBytes();
  void InplaceCopy(const StoragePy &src, bool non_blocking = false);
  std::string device();

 private:
  StorageBasePtr storage_base_;
};
}  // namespace hal
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_IR_STORAGE_PY_H
