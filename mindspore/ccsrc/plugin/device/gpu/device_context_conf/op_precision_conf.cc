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
#include "op_precision_conf.h"
#include "utils/log_adapter.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {
std::shared_ptr<OpPrecisionConf> OpPrecisionConf::inst_context_ = nullptr;

std::shared_ptr<OpPrecisionConf> OpPrecisionConf::GetInstance() {
  static std::once_flag inst_context_init_flag_ = {};
  std::call_once(inst_context_init_flag_, [&]() {
    if (inst_context_ == nullptr) {
      MS_LOG(DEBUG) << "Create new mindspore OpPrecisionConf";
      inst_context_ = std::make_shared<OpPrecisionConf>();
    }
  });
  MS_EXCEPTION_IF_NULL(inst_context_);
  return inst_context_;
}

std::string OpPrecisionConf::matmul_allow_tf32() {
  if (!matmul_allow_tf32_.empty()) {
    return matmul_allow_tf32_;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto allow_matmul_tf32 = ms_context->get_param<std::string>(MS_CTX_MATMUL_ALLOW_TF32);
  return allow_matmul_tf32;
}

std::string OpPrecisionConf::conv_allow_tf32() {
  if (!conv_allow_tf32_.empty()) {
    return conv_allow_tf32_;
  }
  auto ms_context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto conv_allow_tf32 = ms_context->get_param<std::string>(MS_CTX_CONV_ALLOW_TF32);
  return conv_allow_tf32;
}

void RegOpPrecisionConf(py::module *m) {
  (void)py::class_<OpPrecisionConf, std::shared_ptr<OpPrecisionConf>>(*m, "OpPrecisionConf")
    .def_static("get_instance", &OpPrecisionConf::GetInstance, "Get OpPrecisionConf instance.")
    .def("matmul_allow_hf32", &OpPrecisionConf::set_matmul_allow_tf32, "Matmul Op allow fp32 to tf32.")
    .def("conv_allow_hf32", &OpPrecisionConf::set_conv_allow_tf32, "Conv Op allow fp32 tp tf32.");
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore