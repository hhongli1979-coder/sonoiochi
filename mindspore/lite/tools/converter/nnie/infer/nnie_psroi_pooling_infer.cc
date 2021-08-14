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

#include "infer/nnie_psroi_pooling_infer.h"
#include <iostream>
#include <vector>
#include <memory>
#include "common/nnie_infer_util.h"
#include "include/errorcode.h"
#include "securec.h"
#include "utils/log_adapter.h"
#include "include/registry/register_kernel_interface.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace kernel {
std::shared_ptr<KernelInterface> NniePSROIPoolingInferCreater() {
  auto nnie_psroi_pooling_infer = new (std::nothrow) NniePSROIPoolingInterface();
  if (nnie_psroi_pooling_infer == nullptr) {
    MS_LOG(ERROR) << "new nnie psroi_pooling infer failed.";
    return nullptr;
  }
  return std::shared_ptr<KernelInterface>(nnie_psroi_pooling_infer);
}
Status NniePSROIPoolingInterface::Infer(std::vector<mindspore::MSTensor> *inputs,
                                        std::vector<mindspore::MSTensor> *outputs, const schema::Primitive *primitive) {
  auto status = nnie::CheckCustomInputOutput(*inputs, *outputs, primitive);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Check custom input output failed.";
    return kLiteError;
  }
  auto param = primitive->value_as_Custom();
  if (param->type()->str() != "PSROIPooling") {
    MS_LOG(ERROR) << "current custom node isn't psroi_pooling op";
    return kLiteError;
  }

  bool has_output_dim = false;
  bool has_group_size = false;
  int output_dim = 0;
  int group_size = 0;
  for (size_t i = 0; i < param->attr()->size(); i++) {
    if (param->attr()->Get(i)->name()->str() == "output_dim") {
      auto output_dim_attr = param->attr()->Get(i);
      if (memcpy_s(&output_dim, sizeof(int32_t), output_dim_attr->data()->data(), output_dim_attr->data()->size()) !=
          EOK) {
        MS_LOG(ERROR) << "memcpy_s failed.";
        return kLiteError;
      }
      has_output_dim = true;
    }
    if (param->attr()->Get(i)->name()->str() == "group_size") {
      auto group_size_attr = param->attr()->Get(i);
      if (memcpy_s(&group_size, sizeof(int32_t), group_size_attr->data()->data(), group_size_attr->data()->size()) !=
          EOK) {
        MS_LOG(ERROR) << "memcpy_s failed.";
        return kLiteError;
      }
      has_group_size = true;
    }
  }
  if (!has_output_dim || !has_group_size) {
    MS_LOG(ERROR) << "Custom op should have output_dim and group_size attr.";
    return kLiteError;
  }

  int pooled_h = group_size;
  int pooled_w = group_size;

  const auto &psroi = (*inputs)[1];
  auto &output = (*outputs)[0];
  std::vector<int64_t> output_shape(4);
  output_shape[0] = psroi.Shape().at(0);
  output_shape[1] = output_dim;
  output_shape[2] = pooled_h;
  output_shape[3] = pooled_w;
  output.SetShape(output_shape);
  return kSuccess;
}
REGISTER_CUSTOM_KERNEL_INTERFACE(NNIE, PSROIPooling, NniePSROIPoolingInferCreater)

}  // namespace kernel
}  // namespace mindspore
