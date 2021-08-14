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

#include "infer/nnie_custom_infer.h"
#include <vector>
#include <memory>
#include <iostream>
#include "utils/log_adapter.h"
#include "include/errorcode.h"
#include "include/registry/register_kernel_interface.h"

using mindspore::kernel::CustomInterface;
using mindspore::kernel::KernelInterface;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Custom;
#define MAX_SIZE 1024

namespace mindspore {
namespace kernel {
std::shared_ptr<KernelInterface> CustomInferCreater() {
  auto infer = new (std::nothrow) CustomInterface();
  if (infer == nullptr) {
    MS_LOG(ERROR) << "new custom infer is nullptr";
    return nullptr;
  }
  return std::shared_ptr<KernelInterface>(infer);
}
Status CustomInterface::Infer(std::vector<mindspore::MSTensor> *inputs, std::vector<mindspore::MSTensor> *outputs,
                              const schema::Primitive *primitive) {
  char buf[MAX_SIZE];
  if (inputs->empty()) {
    MS_LOG(ERROR) << "Inputs size 0";
    return kLiteError;
  }
  if (outputs->empty()) {
    MS_LOG(ERROR) << "Outputs size 0";
    return kLiteError;
  }
  if (primitive->value_type() != schema::PrimitiveType_Custom) {
    MS_LOG(ERROR) << "Primitive type is not PrimitiveType_Custom";
    return kLiteError;
  }

  auto op = primitive->value_as_Custom();
  if (op->attr()->size() < 1) {
    MS_LOG(ERROR) << "There are at least 1 attribute of Custom";
    return kLiteError;
  }
  bool has_outputs_shape = false;
  for (size_t i = 0; i < op->attr()->size(); i++) {
    if (op->attr()->Get(i)->name()->str() == "outputs_shape") {
      auto output_info = op->attr()->Get(i)->data();
      int buf_size = static_cast<int>(output_info->size());
      for (int j = 0; j < buf_size; j++) {
        buf[j] = static_cast<char>(output_info->Get(j));
      }
      has_outputs_shape = true;
      break;
    }
  }
  if (!has_outputs_shape) {
    MS_LOG(ERROR) << "Custom op should have outputs shape";
    return kLiteError;
  }

  size_t id = 0;
  char delims[] = ",";
  char *res = nullptr;
  char *save_ptr = nullptr;
  res = strtok_r(buf, delims, &save_ptr);
  while (res != nullptr && id < outputs->size()) {
    int64_t ndims = strtol(res, &res, 10);
    int j = 0;
    std::vector<int64_t> shape;
    shape.resize(ndims);
    for (; j < ndims; j++) {
      res = strtok_r(nullptr, delims, &save_ptr);
      shape[j] = static_cast<int64_t>(strtol(res, &res, 10));
    }
    (*outputs)[id].SetShape(shape);

    id = id + 1;
    res = strtok_r(nullptr, delims, &save_ptr);
  }
  return kSuccess;
}

REGISTER_CUSTOM_KERNEL_INTERFACE(NNIE, NNIE, CustomInferCreater);
}  // namespace kernel
}  // namespace mindspore
