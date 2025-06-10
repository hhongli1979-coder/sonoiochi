/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef LITE_HIAI_MODEL_KERNEL_H
#define LITE_HIAI_MODEL_KERNEL_H
#include <vector>
#include <utility>
#include "include/api/kernel.h"
#include "src/common/log_adapter.h"
#include "src/litert/inner_context.h"
#include "include/errorcode.h"
#include "include/compatible/hiai_base_types_cpt.h"
#include "include/compatible/AiTensor.h"
#include "include/HiAiModelManagerService.h"

namespace mindspore {
class HIAIModelKernel : public kernel::Kernel {
    /**
     * We decide to make the whole model into one kernel.
     * */
  public:
    HIAIModelKernel(const std::vector<MSTensor>& inputs, const std::vector<MSTensor>& outputs, uint8_t* hiai_model_buffer,
      size_t hiai_model_size, int32_t frequency_type, int32_t device_type)
      : kernel::Kernel(inputs, outputs, nullptr, nullptr), hiai_model_buffer_(hiai_model_buffer), hiai_model_size_(hiai_model_size),
      frequency_type_(frequency_type), device_type_(device_type) {
    }
    int Prepare() override;
    int ReSize() override { return kSuccess; }
    int Execute() override;
    ~HIAIModelKernel() {
      model_manager_client_ = nullptr;
      model_builder = nullptr;
      for (auto t : hiai_inputs_tensors_) {
        t.reset();
      }
      hiai_inputs_tensors_.clear();
      for (auto t : hiai_inputs_tensors_) {
        t.reset();
      }
      hiai_inputs_tensors_.clear();
    };

  private:
    int Build(uint8_t* modelData, size_t modelDataLength);
    int InitHiaiIOTensors();
    int UpdateInputTensorVec(const std::vector<hiai::TensorDimension>& input_dimension);
    int UpdateOutputTensorVec(const std::vector<hiai::TensorDimension>& output_dimension);
    int Predict();
    int ConvertMSTensorToHiaiTensor();
    int ConvertHiaiTensorToMSTensor();
    std::shared_ptr<hiai::AiModelMngerClient> model_manager_client_ = nullptr;
    std::shared_ptr<hiai::AiModelBuilder> model_builder = nullptr;
    std::string model_name_ = "Third_Party_Model";
    uint8_t* hiai_model_buffer_;
    size_t hiai_model_size_;
    int32_t frequency_type_ = -1;
    int32_t device_type_ = -1;
    std::vector<std::shared_ptr<hiai::AiTensor>> hiai_inputs_tensors_;
    std::vector<std::shared_ptr<hiai::AiTensor>> hiai_outputs_tensors_;
  };
}  // namespace mindspore

#endif  // LITE_HIAI_MODEL_KERNEL_H
