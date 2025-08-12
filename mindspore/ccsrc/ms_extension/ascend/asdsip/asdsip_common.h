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

#ifndef MINDSPORE_CCSRC_MS_EXTENSION_ASCEND_ASDSIP_COMMON_H_
#define MINDSPORE_CCSRC_MS_EXTENSION_ASCEND_ASDSIP_COMMON_H_

#include <string>
#include <memory>
#include <mutex>
#include <utility>
#include <list>
#include <unordered_map>
#include "ms_extension/ascend/asdsip/asdsip_utils.h"

namespace ms::pynative {
using FFTHandlePair = std::pair<uint64_t, asdFftHandle>;
class FFTCache {
 public:
  explicit FFTCache(size_t capaticy) : capaticy_(capaticy) {}
  ~FFTCache() { Clear(); }
  asdFftHandle Get(const FFTParam &param);
  size_t GetSize() { return fft_cache_.size(); }
  void Clear();

 private:
  size_t capaticy_;
  std::list<FFTHandlePair> fft_cache_;
  std::unordered_map<uint64_t, std::list<FFTHandlePair>::iterator> fft_map_;
  std::mutex mtx_;
};

class EXTENSION_API AsdSipFFTOpRunner : public PyboostRunner {
 public:
  explicit AsdSipFFTOpRunner(std::string op_name) : PyboostRunner(op_name) {}
  inner::MemBlockPtr _MallocDeviceAddress() override;
  size_t CalcWorkspace() override;
  void LaunchKernel() override;
  void Init(const FFTParam &param);

 protected:
  void _Run() override;

 private:
  asdFftHandle asd_fft_handle_;
  uint64_t workspace_size_{0};
  aclTensor *input_tensor_;
  aclTensor *output_tensor_;
};

inline void LaunchAsdSipFFT(const std::string &op_name, const FFTParam &fft_param, const ms::Tensor &input,
                     const ms::Tensor &output) {
  auto runner = std::make_shared<AsdSipFFTOpRunner>(op_name);
  runner->Init(fft_param);
  runner->Run({input}, {output});
  return;
}
}  // namespace ms::pynative
#endif  // MINDSPORE_CCSRC_MS_EXTENSION_ASCEND_ASDSIP_COMMON_H_
