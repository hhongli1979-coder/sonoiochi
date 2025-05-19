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
#include "frontend/ir/storage_py.h"
#include <utility>
#include "include/common/pybind_api/api_register.h"

namespace mindspore {
namespace hal {
StoragePy::~StoragePy() { storage_base_ = nullptr; }

uintptr_t StoragePy::DataPtr() { return storage_base_->DataPtr(); }

void StoragePy::InplaceReSize(size_t size) { return storage_base_->InplaceReSize(size); }

size_t StoragePy::NBytes() { return storage_base_->NBytes(); }

void StoragePy::InplaceCopy(const StoragePy &src, bool non_blocking) {
  return storage_base_->InplaceCopy(src.storage_base_, non_blocking);
}

std::string StoragePy::device() { return storage_base_->device(); }

void RegStorage(py::module *m) {
  (void)py::class_<StoragePy, std::shared_ptr<StoragePy>>(*m, "StoragePy")
    .def(py::init<const StoragePy &>())
    .def("data_ptr", &StoragePy::DataPtr)
    .def("resize_", &StoragePy::InplaceReSize)
    .def("nbytes", &StoragePy::NBytes)
    .def("size", &StoragePy::NBytes)
    .def("copy_", &StoragePy::InplaceCopy)
    .def_property_readonly("deivce", &StoragePy::device);
}
}  // namespace hal
}  // namespace mindspore
