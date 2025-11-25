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

#include "kernel/ascend/custom/pyboost_impl/asdsip/asdsip_common.h"

namespace ms::pynative {
constexpr size_t kDefaultCacheSize = 50;
using FFTHandlePair = std::pair<uint64_t, asdFftHandle>;

class FFTCache {
 public:
  static FFTCache &GetInstance() {
    static FFTCache instance(kDefaultCacheSize);
    return instance;
  }
  asdFftHandle Get(const FFTParam &param) {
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
  size_t GetSize() { return fft_cache_.size(); }
  void SetSize(size_t capaticy) {
    capaticy_ = capaticy;
    std::lock_guard<std::mutex> lock(mtx_);
    while (fft_cache_.size() > capaticy_) {
      DestrotyHandle(fft_cache_.back().second);
      fft_map_.erase(fft_cache_.back().first);
      fft_cache_.pop_back();
    }
  }
  void Clear() {
    for (auto &item : fft_cache_) {
      DestrotyHandle(item.second);
    }
    fft_map_.clear();
    fft_cache_.clear();
  }

 private:
  explicit FFTCache(size_t capaticy) : capaticy_(capaticy) {}
  size_t capaticy_;
  std::list<FFTHandlePair> fft_cache_;
  std::unordered_map<uint64_t, std::list<FFTHandlePair>::iterator> fft_map_;
  std::mutex mtx_;
};

size_t AsdSipFFTOpRunner::cache_capaticy_ = kDefaultCacheSize;
bool AsdSipFFTOpRunner::cache_set_flag_ = false;
void AsdSipFFTOpRunner::SetCacheSize(size_t capaticy) { cache_capaticy_ = capaticy; }

void AsdSipFFTOpRunner::Init(const FFTParam &param) {
  if (!cache_set_flag_) {
    FFTCache::GetInstance().SetSize(cache_capaticy_);
    cache_set_flag_ = true;
  }
  _device_context_->device_res_manager_->BindDeviceToCurrentThread(false);
  asd_fft_handle_ = FFTCache::GetInstance().Get(param);
}

void AsdSipFFTOpRunner::ProcessWithWorkspace() {
  AsdFftSetWorkSpace(asd_fft_handle_, _workspace_ptr_);
  AsdFftSetStream(asd_fft_handle_, stream());

  // Process all input tensors
  input_tensors_.clear();
  input_tensors_.reserve(_inputs_.size());
  for (size_t i = 0; i < _inputs_.size(); ++i) {
    if (_inputs_[i].is_defined() && !_inputs_[i].is_contiguous()) {
      input_tensors_.push_back(mindspore::device::ascend::ConvertType(_inputs_[i].contiguous().tensor()));
    } else {
      input_tensors_.push_back(mindspore::device::ascend::ConvertType(_inputs_[i].tensor()));
    }
  }

  // Process all output tensors
  output_tensors_.clear();
  output_tensors_.reserve(_outputs_.size());
  for (size_t i = 0; i < _outputs_.size(); ++i) {
    output_tensors_.push_back(mindspore::device::ascend::ConvertType(_outputs_[i].tensor()));
  }
}

size_t AsdSipFFTOpRunner::CalcWorkspace() {
  AsdFftGetWorkSpaceSize(asd_fft_handle_, workspace_size_);
  return workspace_size_;
}

/// \brief Get cached AsdSip FFT function pointer with type safety
/// \tparam FuncType The function pointer type to return
/// \param op_name The operation name (e.g., "asdFftExecC2C", "asdFftExecC2CSeparated")
/// \return Typed function pointer
///
/// This function maintains a unified cache for all FFT function pointers.
/// Each op_name is unique and maps to a specific function signature.
/// Thread-safe with internal mutex protection.
/// Using template ensures type safety at compile time.
/// Conversion is done internally via reinterpret_cast (POSIX guarantees this is safe).
template <typename FuncType>
inline FuncType GetCachedFftFuncPtr(const std::string &op_name) {
  static std::unordered_map<std::string, void *> func_cache;
  static std::mutex cache_mutex;

  std::lock_guard<std::mutex> lock(cache_mutex);

  auto iter = func_cache.find(op_name);
  void *func_ptr = nullptr;

  if (iter != func_cache.end()) {
    func_ptr = iter->second;
  } else {
    // Load function pointer from AsdSip library
    func_ptr = GetAsdSipApiFuncAddr(op_name.c_str());
    if (func_ptr == nullptr) {
      MS_LOG(EXCEPTION) << "Failed to get function pointer for " << op_name;
    }
    func_cache[op_name] = func_ptr;
  }

  // Convert void* to function pointer (POSIX guarantees this conversion is safe)
  return reinterpret_cast<FuncType>(func_ptr);
}

void AsdSipFFTOpRunner::_Run() { PyboostRunner::_Run(); }

int AsdSipFFTOpRunner::LaunchIn1Out1Kernel() {
  // Template parameter ensures type safety - compiler checks the function signature
  auto asd_fft_exec = GetCachedFftFuncPtr<AsdFftExecFuncIn1Out1>(_op_name_);
  return asd_fft_exec(asd_fft_handle_, input_tensors_[0], output_tensors_[0]);
}

int AsdSipFFTOpRunner::LaunchIn2Out2Kernel() {
  // Template parameter ensures type safety - compiler checks the function signature
  auto asd_fft_exec = GetCachedFftFuncPtr<AsdFftExecFuncIn2Out2>(_op_name_);
  return asd_fft_exec(asd_fft_handle_, input_tensors_[0], input_tensors_[1], output_tensors_[0], output_tensors_[1]);
}

void AsdSipFFTOpRunner::LaunchKernel() {
  int ret = 0;

  // Select appropriate execution function based on input/output count
  if (input_tensors_.size() == 1 && output_tensors_.size() == 1) {
    ret = LaunchIn1Out1Kernel();
  } else if (input_tensors_.size() == 2 && output_tensors_.size() == 2) {
    ret = LaunchIn2Out2Kernel();
  } else {
    MS_LOG(EXCEPTION) << "Unsupported input/output configuration: " << input_tensors_.size() << " inputs, "
                      << output_tensors_.size() << " outputs. Only (1,1) and (2,2) are supported.";
  }

  if (ret != 0) {
    MS_LOG(EXCEPTION) << "Execute " << _op_name_ << " failed, ret: " << ret;
  }

  // Release all tensors
  for (auto tensor : input_tensors_) {
    mindspore::device::ascend::Release(tensor);
  }
  for (auto tensor : output_tensors_) {
    mindspore::device::ascend::Release(tensor);
  }
}
}  // namespace ms::pynative
