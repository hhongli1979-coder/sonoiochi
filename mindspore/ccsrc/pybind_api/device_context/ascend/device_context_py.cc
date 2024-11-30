/**

Copyright 2020-2024 Huawei Technologies Co., Ltd
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/
#include <pybind11/functional.h>
#include <pybind11/chrono.h>
#include "plugin/device/ascend/device_context_conf/op_precision_conf.h"
#include "utils/log_adapter.h"
#include "include/common/pybind_api/api_register.h"
namespace mindspore {
void SetPrecisionMode(device::ascend::OpPrecisionConf &op_precision, const std::string &value) {
  MS_LOG(WARNING) << "SetPrecisionMode: " << value;

  op_precision.SetPrecisionMode(value);
}

void RegDeviceCtxDefs(const py::module *m) {
  (void)py::class_device::ascend::OpPrecisionConf(*m, "OpPrecisionConf")
    .def_static("get_instance", &device::ascend::OpPrecisionConf::GetInstance, "Get OpPrecisionConf instance.")
    .def("set_precision_mode", &SetPrecisionMode, "Set Precision Mode.");
}
}  // namespace mindspore