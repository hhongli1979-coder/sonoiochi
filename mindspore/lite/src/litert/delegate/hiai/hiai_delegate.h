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
#ifndef MINDSPORE_HIAI_NNR_DELEGATE_H
#define MINDSPORE_HIAI_NNR_DELEGATE_H

#include <vector>
#include "include/api/delegate.h"
#include "include/model.h"
#include "src/litert/inner_context.h"
#include "include/HiAiModelManagerService.h"
#include "hiai_model_kernel.h"
#include "schema/model_generated.h"

namespace mindspore {
namespace lite {
class HIAIDelegate : public Delegate {
 public:
  HIAIDelegate() = default;
  HIAIDelegate(const HIAIDeviceInfo &hiai_device_info) : hiai_device_info_(hiai_device_info) {}
  ~HIAIDelegate() override;
  Status Init() override;
  Status Build(DelegateModel<schema::Primitive> *model) override;
  void ShallowCopyLiteGraph(const lite::LiteGraph &liteGraph);
  void FreeLiteGraph(lite::LiteGraph **liteGraph);

 private:
  bool IsSupportNPU();
  bool CheckDDKVerGreatEqual(const std::string &spec_version);
  int CompareVersion(const std::string &version1, const std::string &version2);
  bool IsCustomModel() const;
  Status CheckTensorSupported(const schema::Tensor *primitive);
  bool NeedBitUpackCheck(const schema::Tensor &src_tensor);
  int DecompressTensor(const schema::Tensor &src_tensor);
  int32_t frequency_type_ = 1;  // hiai::AiModelDescription_Frequency_LOW
  int32_t device_type_ = 3;     // CPU
  uint8_t *model_buffer_;
  size_t model_size_;
  HIAIDeviceInfo hiai_device_info_;
  LiteGraph *lite_graph_ = nullptr;
  std::string cache_dir_{};
  bool is_support_npu_ = false;
  std::vector<mindspore::MSTensor> in_tensors_;
  std::vector<mindspore::MSTensor> out_tensors_;
};
}  // namespace lite
}  // namespace mindspore

#endif  // MINDSPORE_HIAI_NNR_DELEGATE_H