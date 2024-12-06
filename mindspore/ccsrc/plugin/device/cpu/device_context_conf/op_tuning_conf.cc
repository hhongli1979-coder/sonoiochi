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
#include "plugin/device/cpu/device_context_conf/op_tuning_conf.h"
#include "utils/ms_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace cpu {
void RegOpTuningConf(py::module *m) {
  (void)py::class_<CPUOpTuningConf, std::shared_ptr<CPUOpTuningConf>>(*m, "CPUOpTuningConf")
    .def_static("get_instance", &CPUOpTuningConf::GetInstance, "Get CPUOpTuningConf instance.")
    .def("set_threads_num", &CPUOpTuningConf::set_threads_num, "Set threads num.")
    .def("is_threads_num_configured", &CPUOpTuningConf::IsThreadsNumConfigured, "Is threads num configured.");
}

std::shared_ptr<CPUOpTuningConf> CPUOpTuningConf::inst_context_ = nullptr;

CPUOpTuningConf::CPUOpTuningConf() : threads_num_(25) {}

CPUOpTuningConf::~CPUOpTuningConf() = default;

std::shared_ptr<CPUOpTuningConf> CPUOpTuningConf::GetInstance() {
  static std::once_flag inst_context_init_flag_;
  std::call_once(inst_context_init_flag_, [&]() {
    if (inst_context_ == nullptr) {
      MS_LOG(DEBUG) << "Create CPUOpTuningConf";
      inst_context_ = std::make_shared<CPUOpTuningConf>();
    }
  });
  MS_EXCEPTION_IF_NULL(inst_context_);
  return inst_context_;
}
}  // namespace cpu
}  // namespace device
}  // namespace mindspore
