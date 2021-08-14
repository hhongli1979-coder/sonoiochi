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

#include "infer/nnie_upsample_infer.h"
#include <iostream>
#include <vector>
#include <map>
#include <memory>
#include <string>
#include "utils/log_adapter.h"
#include "common/nnie_infer_util.h"
#include "include/errorcode.h"
#include "securec.h"
#include "include/registry/register_kernel_interface.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
namespace kernel {
std::shared_ptr<KernelInterface> NnieUpsampleInferCreater() {
  auto nnie_upsample_infer = new (std::nothrow) NnieUpsampleInterface();
  if (nnie_upsample_infer == nullptr) {
    MS_LOG(ERROR) << "new nnie upsample infer failed.";
    return nullptr;
  }
  return std::shared_ptr<KernelInterface>(nnie_upsample_infer);
}
Status NnieUpsampleInterface::Infer(std::vector<mindspore::MSTensor> *inputs, std::vector<mindspore::MSTensor> *outputs,
                                    const schema::Primitive *primitive) {
  auto status = nnie::CheckCustomInputOutput(*inputs, *outputs, primitive);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Check custom input output failed.";
    return kLiteError;
  }
  auto param = primitive->value_as_Custom();
  if (param->type()->str() != "Upsample") {
    MS_LOG(ERROR) << "current custom node isn't upsample op";
    return kLiteError;
  }

  const auto &input_0 = (*inputs)[0];
  int upsample_h = 0;
  int upsample_w = 0;
  std::map<std::string, const flatbuffers::Vector<uint8_t> *> custom_attrs;

  if (inputs->size() == 2) {
    for (size_t i = 0; i < param->attr()->size(); i++) {
      custom_attrs.insert({param->attr()->Get(i)->name()->str(), param->attr()->Get(i)->data()});
    }
    if (custom_attrs.count("upsample_h") + custom_attrs.count("upsample_w") + custom_attrs.count("scale_h") +
          custom_attrs.count("scale_w") + custom_attrs.count("pad_out_h") + custom_attrs.count("pad_out_w") <
        6) {
      MS_LOG(ERROR) << "Custom op should have upsample_h, upsample_w, scale_h, scale-w, pad_out_h and pad_out_w attr.";
      return kLiteError;
    }
    int scale_h, scale_w;
    bool pad_out_h, pad_out_w;
    if (memcpy_s(&upsample_h, sizeof(int32_t), custom_attrs["upsample_h"]->data(),
                 custom_attrs["upsample_h"]->size()) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return kLiteError;
    }
    if (memcpy_s(&upsample_w, sizeof(int32_t), custom_attrs["upsample_w"]->data(),
                 custom_attrs["upsample_w"]->size()) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return kLiteError;
    }
    if (memcpy_s(&scale_h, sizeof(int32_t), custom_attrs["scale_h"]->data(), custom_attrs["scale_h"]->size()) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return kLiteError;
    }
    if (memcpy_s(&scale_w, sizeof(int32_t), custom_attrs["scale_w"]->data(), custom_attrs["scale_w"]->size()) != EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return kLiteError;
    }
    if (memcpy_s(&pad_out_h, sizeof(bool), custom_attrs["pad_out_h"]->data(), custom_attrs["pad_out_h"]->size()) !=
        EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return kLiteError;
    }
    if (memcpy_s(&pad_out_w, sizeof(bool), custom_attrs["pad_out_w"]->data(), custom_attrs["pad_out_w"]->size()) !=
        EOK) {
      MS_LOG(ERROR) << "memcpy_s failed.";
      return kLiteError;
    }

    if (upsample_h <= 0 || upsample_w <= 0) {
      upsample_h = input_0.Shape().at(2) * scale_h - static_cast<int>(pad_out_h);
      upsample_w = input_0.Shape().at(3) * scale_w - static_cast<int>(pad_out_w);
    }
  } else if (inputs->size() == 1) {
    bool has_upsample_scale = false;
    int upsample_scale = 0;
    for (size_t i = 0; i < param->attr()->size(); i++) {
      if (param->attr()->Get(i)->name()->str() == "upsample_scale") {
        auto upsample_scale_attr = param->attr()->Get(i);
        if (memcpy_s(&upsample_scale, sizeof(int32_t), upsample_scale_attr->data()->data(),
                     upsample_scale_attr->data()->size()) != EOK) {
          MS_LOG(ERROR) << "memcpy_s failed.";
          return kLiteError;
        }
        has_upsample_scale = true;
        break;
      }
    }
    if (!has_upsample_scale) {
      MS_LOG(ERROR) << "Custom op should have upsample_scale attr.";
      return kLiteError;
    }
    upsample_h = input_0.Shape().at(2) * upsample_scale;
    upsample_w = input_0.Shape().at(3) * upsample_scale;
  }
  auto &output = (*outputs)[0];
  std::vector<int64_t> output_shape(4);
  output_shape[0] = input_0.Shape().at(0);
  output_shape[1] = input_0.Shape().at(1);
  output_shape[2] = upsample_h;
  output_shape[3] = upsample_w;
  output.SetShape(output_shape);
  return kSuccess;
}
REGISTER_CUSTOM_KERNEL_INTERFACE(NNIE, Upsample, NnieUpsampleInferCreater)

}  // namespace kernel
}  // namespace mindspore
