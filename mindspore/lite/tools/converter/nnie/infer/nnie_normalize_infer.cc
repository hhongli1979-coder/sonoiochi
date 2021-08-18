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

#include "infer/nnie_normalize_infer.h"
#include <iostream>
#include <vector>
#include <memory>
#include "common/nnie_infer_util.h"
#include "utils/log_adapter.h"
#include "include/errorcode.h"
#include "include/registry/register_kernel_interface.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace kernel {
std::shared_ptr<KernelInterface> NnieNormalizeInferCreater() {
  auto nnie_normalize_infer = new (std::nothrow) NnieNormalizeInterface();
  if (nnie_normalize_infer == nullptr) {
    MS_LOG(ERROR) << "new nnie normalize infer failed.";
    return nullptr;
  }
  return std::shared_ptr<KernelInterface>(nnie_normalize_infer);
}
Status NnieNormalizeInterface::Infer(std::vector<mindspore::MSTensor> *inputs,
                                     std::vector<mindspore::MSTensor> *outputs, const schema::Primitive *primitive) {
  auto status = nnie::CheckCustomInputOutput(*inputs, *outputs, primitive);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Check custom input output failed.";
    return kLiteError;
  }
  auto param = primitive->value_as_Custom();
  if (param->type()->str() != "Normalize") {
    MS_LOG(ERROR) << "current custom node isn't normalize op";
    return kLiteError;
  }
  const auto &input = (*inputs)[0];
  auto &output = (*outputs)[0];
  //  output->data_type_ = input->data_type();
  //  output->format_ = input->format();  // TODO data_type && format needs to be set.
  output.SetShape(input.Shape());
  return kSuccess;
}
REGISTER_CUSTOM_KERNEL_INTERFACE(NNIE, Normalize, NnieNormalizeInferCreater)

}  // namespace kernel
}  // namespace mindspore
