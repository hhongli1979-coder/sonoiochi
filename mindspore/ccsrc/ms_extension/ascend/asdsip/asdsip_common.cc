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

#include "ascend/asdsip/asdsip_common.h"

namespace ms::pynative {

static FFTCache fft_cache(50);

asdFftHandle FFTCache::Get(const FFTParam &param) {
  uint64_t hash = HashFFTParam(param);
  std::lock_guard<std::mutex> lock(mtx_);
  auto iter = fft_map_.find(hash);
  if (iter != fft_map_.end()) {
    fft_cache_.splice(fft_cache_.begin(), fft_cache_, iter->second);
    return fft_cache_.front().second;
  } else {
    asdFftHandle handle = CreateHandle(param);
    fft_cache_.push_front({hash, handle});
    fft_map_[hash] = fft_cache_.begin();
    if (fft_cache_.size() > capaticy_) {
      DestrotyHandle(fft_cache_.back().second);
      fft_map_.erase(fft_cache_.back().first);
      fft_cache_.pop_back();
    }
    return handle;
  }
}

void FFTCache::Clear() {
  for (auto &item : fft_cache_) {
    DestrotyHandle(item.second);
  }
  fft_map_.clear();
  fft_cache_.clear();
}

void AsdSipFFTOpRunner::Init(const FFTParam &param) { asd_fft_handle_ = fft_cache.Get(param); }

inner::MemBlockPtr AsdSipFFTOpRunner::_MallocDeviceAddress() {
  auto mem_block = PyboostRunner::_MallocDeviceAddress();
  AsdFftSetWorkSpace(asd_fft_handle_, _workspace_ptr_);
  AsdFftSetStream(asd_fft_handle_, stream());
  return mem_block;
}

size_t AsdSipFFTOpRunner::CalcWorkspace() {
  AsdFftGetWorkSpaceSize(asd_fft_handle_, workspace_size_);
  return workspace_size_;
}

void AsdSipFFTOpRunner::_Run() { PyboostRunner::_Run(); }

void AsdSipFFTOpRunner::LaunchKernel() {
  static const auto asd_fft_exec_symbol = GetAsdSipApiFuncAddr(_op_name_.c_str());
  static const auto asd_fft_exec = reinterpret_cast<AsdFftExecFunc>(asd_fft_exec_symbol);
  if (asd_fft_exec == nullptr) {
    MS_LOG(EXCEPTION) << "Get asdFftExec " << _op_name_ << "failed";
  }
  if (_inputs_[0].is_defined() && !_inputs_[0].is_contiguous()) {
    input_tensor_ = mindspore::device::ascend::ConvertType(_inputs_[0].contiguous().tensor());
  } else {
    input_tensor_ = mindspore::device::ascend::ConvertType(_inputs_[0].tensor());
  }
  output_tensor_ = mindspore::device::ascend::ConvertType(_outputs_[0].tensor());
  auto ret = asd_fft_exec(asd_fft_handle_, input_tensor_, output_tensor_);
  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Execute " << _op_name_ << " failed, ret: " << ret;
  }
  MS_LOG(WARNING) << "after ret";
  //mindspore::device::ascend::Release(input_tensor_);
  //mindspore::device::ascend::Release(output_tensor_);
}
}  // namespace ms::pynative
