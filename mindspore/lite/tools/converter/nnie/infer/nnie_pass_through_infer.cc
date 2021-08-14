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

#include "infer/nnie_pass_through_infer.h"
#include <iostream>
#include <vector>
#include <memory>
#include "common/nnie_infer_util.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "securec.h"
#include "include/registry/register_kernel_interface.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace kernel {
std::shared_ptr<KernelInterface> NniePassThroughInferCreater() {
  auto nnie_pass_through_infer = new (std::nothrow) NniePassThroughInterface();
  if (nnie_pass_through_infer == nullptr) {
    MS_LOG(ERROR) << "new nnie pass_through infer failed.";
    return nullptr;
  }
  return std::shared_ptr<KernelInterface>(nnie_pass_through_infer);
}
Status NniePassThroughInterface::Infer(std::vector<mindspore::MSTensor> *inputs,
                                       std::vector<mindspore::MSTensor> *outputs, const schema::Primitive *primitive) {
  auto status = nnie::CheckCustomInputOutput(*inputs, *outputs, primitive);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Check custom input output failed.";
    return kLiteError;
  }
  auto param = primitive->value_as_Custom();
  if (param->type()->str() != "PassThrough") {
    MS_LOG(ERROR) << "current custom node isn't pass_through op";
    return kLiteError;
  }

  bool has_num_output = false;
  bool has_block_height = false;
  bool has_block_width = false;
  uint32_t num_output = 0;
  uint32_t block_height = 0;
  uint32_t block_width = 0;
  for (size_t i = 0; i < param->attr()->size(); i++) {
    if (param->attr()->Get(i)->name()->str() == "num_output") {
      auto num_output_attr = param->attr()->Get(i);
      if (memcpy_s(&num_output, sizeof(uint32_t), num_output_attr->data()->data(), num_output_attr->data()->size()) !=
          EOK) {
        MS_LOG(ERROR) << "memcpy_s failed.";
        return kLiteError;
      }
      has_num_output = true;
    }
    if (param->attr()->Get(i)->name()->str() == "block_height") {
      auto block_height_attr = param->attr()->Get(i);
      if (memcpy_s(&block_height, sizeof(uint32_t), block_height_attr->data()->data(),
                   block_height_attr->data()->size()) != EOK) {
        MS_LOG(ERROR) << "memcpy_s failed.";
        return kLiteError;
      }
      has_block_height = true;
    }
    if (param->attr()->Get(i)->name()->str() == "block_width") {
      auto block_width_attr = param->attr()->Get(i);
      if (memcpy_s(&block_width, sizeof(uint32_t), block_width_attr->data()->data(),
                   block_width_attr->data()->size()) != EOK) {
        MS_LOG(ERROR) << "memcpy_s failed.";
        return kLiteError;
      }
      has_block_width = true;
    }
  }
  if (!has_num_output || !has_block_height || !has_block_width) {
    MS_LOG(ERROR) << "Custom op should have num_output, block_height and block_width attr.";
    return kLiteError;
  }

  const auto &input = (*inputs)[0];
  auto &output = (*outputs)[0];
  std::vector<int64_t> output_shape(4);
  output_shape[0] = input.Shape().at(0);
  output_shape[1] = num_output;
  output_shape[2] = input.Shape().at(2) / block_height;
  output_shape[3] = input.Shape().at(3) / block_width;
  output.SetShape(output_shape);
  return kSuccess;
}
REGISTER_CUSTOM_KERNEL_INTERFACE(NNIE, PassThrough, NniePassThroughInferCreater)

}  // namespace kernel
}  // namespace mindspore
