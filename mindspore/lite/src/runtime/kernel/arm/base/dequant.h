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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_BASE_DEQUANT_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_BASE_DEQUANT_H_

#include <vector>
#include "src/lite_kernel.h"
#include "src/common/utils.h"
#include "src/tensor.h"

namespace mindspore::kernel {
class DequantUtil {
 public:
  static void DequantWeight(const void *src_data, lite::Tensor *input_tensor);

  template <typename T>
  static void DequantData(const void *src_data, lite::Tensor *dst_tensor) {
    const T *quant_data = static_cast<const T *>(src_data);
    auto dequant_data = static_cast<float *>(dst_tensor->data_c());
    if (dst_tensor->shape().size() == kPerBatch &&
        dst_tensor->GetQuantParams().size() == static_cast<size_t>(dst_tensor->shape()[0])) {  // per batch matmul
      auto per_batch_size = dst_tensor->shape()[0];
      auto quant_param = dst_tensor->GetQuantParams();
      for (int i = 0; i < per_batch_size; i++) {
        auto param = quant_param.at(i);
        auto scale = param.scale;
        auto zero_point = param.zeroPoint;
        auto matrix_size = dst_tensor->ElementsNum() / per_batch_size;
        for (int64_t j = 0; j < matrix_size; j++) {
          dequant_data[i * matrix_size + j] =
            static_cast<float>((quant_data[i * matrix_size + j] - zero_point) * scale);
        }
      }
    } else if (dst_tensor->GetQuantParams().size() != kPerTensor) {
      size_t channels = static_cast<size_t>(dst_tensor->Batch());
      if (dst_tensor->GetQuantParams().size() != channels) {
        MS_LOG(ERROR) << "Quant param not equal channel num " << dst_tensor->GetQuantParams().size() << channels;
        free(dequant_data);
        return;
      }
      size_t per_channel_size = dst_tensor->ElementsNum() / channels;
      auto quant_param = dst_tensor->GetQuantParams();
      for (size_t i = 0; i < channels; i++) {
        auto param = quant_param.at(i);
        auto scale = param.scale;
        auto zero_point = param.zeroPoint;
        auto var_corr = param.var_corr;
        auto mean_corr = param.mean_corr;
        if (var_corr < 0 || var_corr > 10) {
          MS_LOG(WARNING) << "unexpeted var_corr: " << var_corr;
          var_corr = 1;
        }
        for (size_t j = 0; j < per_channel_size; j++) {
          auto tmp_dequant_data = (quant_data[per_channel_size * i + j] - zero_point) * scale;
          dequant_data[per_channel_size * i + j] = static_cast<float>(tmp_dequant_data * var_corr + mean_corr);
        }
      }
    } else {
      auto quant_param = dst_tensor->GetQuantParams();
      auto param = quant_param.front();
      auto scale = param.scale;
      auto zero_point = param.zeroPoint;
      for (int64_t j = 0; j < dst_tensor->ElementsNum(); j++) {
        if (param.clusters.size() != 0) {
          int8_t index = quant_data[j];
          if (index > INT8_MAX || index < INT8_MIN) {
            MS_LOG(ERROR) << "KMeans param quant is error.";
            free(dequant_data);
            return;
          }
          dequant_data[j] = static_cast<float>(param.clusters[index - INT8_MIN]);
        } else {
          dequant_data[j] = static_cast<float>((quant_data[j] - zero_point) * scale);
        }
      }
    }
  }
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_ARM_BASE_DEQUANT_H_
