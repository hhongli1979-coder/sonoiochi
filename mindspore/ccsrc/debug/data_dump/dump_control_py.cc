/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#include <vector>
#include <string>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "pybind11/stl_bind.h"
#include "include/backend/debug/data_dump/dump_control.h"
#include "include/backend/debug/data_dump/tensordump_control.h"
#include "utils/ms_context.h"

namespace py = pybind11;
namespace mindspore {

PYBIND11_MODULE(_c_dumpcontrol, m) {
  m.def("_dump_set_dynamic", []() { DumpControl::GetInstance().SetDynamicDump(); });
  m.def("_dump_start", []() { DumpControl::GetInstance().DynamicDumpStart(); });
  m.def("_dump_stop", []() { DumpControl::GetInstance().DynamicDumpStop(); });
  m.def("_dump_set_step", [](const std::vector<size_t> &v) { TensorDumpStepManager::GetInstance().SetDumpStep(v); });
  m.def("_process_file", [](const std::string &filename, const std::string &dtype) -> std::string {
    return TensorDumpStepManager::GetInstance().ProcessFileName(filename, dtype, kPynativeMode);
  });
}

}  // namespace mindspore
