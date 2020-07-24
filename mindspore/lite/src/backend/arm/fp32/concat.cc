/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/backend/arm/fp32/concat.h"
#include <vector>
#include "src/backend/arm/opclib/concat.h"
#include "src/backend/arm/base/common.h"
#include "src/kernel_registry.h"
#include "schema/model_generated.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH::kCPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Concat;

namespace mindspore::kernel {
int ConcatCPUKernel::Init() {
  ConcatBaseCPUKernel::Init();
  auto param = reinterpret_cast<ConcatParameter *>(opParameter);
  auto input_shape = inputs_[0]->shape();
  axis_ = param->axis_ > 0 ? param->axis_ : input_shape.size() + param->axis_;
  schema::Format input0_format = inputs_[0]->GetFormat();
  bool need_convert_format = false;
  for (size_t i = 1; i < inputs_.size(); ++i) {
    if (inputs_[i]->GetFormat() != input0_format) {
      need_convert_format = true;
    }
  }
  if (!need_convert_format) {
    outputs_[0]->SetFormat(input0_format);
    return RET_OK;
  }

  for (size_t i = 0; i < inputs_.size(); ++i) {
    if (inputs_[i]->GetFormat() != schema::Format_NHWC) {
      convert_functions_[i] = LayoutTransform(inputs_[i]->data_type(), inputs_[i]->GetFormat(), schema::Format_NHWC);
      if (convert_functions_[i] == nullptr) {
        MS_LOG(ERROR) << "Can not convert format " << inputs_[i]->GetFormat() << " to " << schema::Format_NHWC;
        return RET_ERROR;
      }

      auto packed_input_size =
        inputs_[i]->Channel() * inputs_[i]->Batch() * inputs_[i]->Height() * inputs_[i]->Width();
      packed_inputs_[i] = reinterpret_cast<float *>(malloc(packed_input_size * sizeof(float)));
      if (packed_inputs_[i] == nullptr) {
        MS_LOG(ERROR) << "malloc memory fail!";
        return RET_ERROR;
      }
      memset(packed_inputs_[i], 0, packed_input_size * sizeof(float));
    } else {
      convert_functions_[i] = nullptr;
      packed_inputs_[i] = nullptr;
    }
  }
  outputs_[0]->SetFormat(schema::Format_NHWC);
  return RET_OK;
}

int ConcatCPUKernel::ReSize() { return RET_OK; }

int ConcatCPUKernel::Run() {
  auto input_num = inputs_.size();
  std::vector<float *> inputs_addr(input_num, nullptr);
  std::vector<int *> inputs_output_shape(input_num + 1, nullptr);

  std::vector<std::vector<int>> shapes;
  for (size_t i = 0; i < input_num; ++i) {
    inputs_addr[i] = reinterpret_cast<float *>(inputs_[i]->Data());
    if (convert_functions_[i] != nullptr) {
      convert_functions_[i](inputs_addr[i], packed_inputs_[i], inputs_[i]->Batch(),
                            inputs_[i]->Height() * inputs_[i]->Width(), inputs_[i]->Channel());
    } else {
      packed_inputs_[i] = inputs_addr[i];
    }

    shapes.push_back(inputs_[i]->shape());
    inputs_output_shape[i] = shapes[i].data();
  }
  auto output_shape = outputs_.at(0)->shape();
  inputs_output_shape[input_num] = output_shape.data();
  auto output_addr = reinterpret_cast<float *>(outputs_.at(0)->Data());

  Concat(packed_inputs_.data(), input_num, axis_, inputs_output_shape.data(), output_shape.size(), output_addr);
  return RET_OK;
}
}  // namespace mindspore::kernel

