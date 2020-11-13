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

#ifndef MINDSPORE_LITE_NNACL_OPTIMIZED_KERNEL_H_
#define MINDSPORE_LITE_NNACL_OPTIMIZED_KERNEL_H_

#include <mutex>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#ifdef __ANDROID__
#include <asm/hwcap.h>
#include "nnacl/nnacl_utils.h"
#endif
#include "src/common/log_adapter.h"

#define OPTIMIZE_SHARED_LIBRARY_PATH "libmindspore-lite-optimize.so"
#define FLOAT16_SHARED_LIBRARY_PATH "libmindspore-lite-fp16.so"

class OptimizeModule {
 private:
  OptimizeModule() {
#ifdef ENABLE_ARM64
    int hwcap_type = 16;
    uint32_t hwcap = getHwCap(hwcap_type);
    if (hwcap & HWCAP_ASIMDDP) {
      MS_LOG(INFO) << "Hardware cap support SMID Dot Product, hwcap: 0x" << hwcap;
      is_support_ = true;
    } else {
      MS_LOG(INFO) << "Hardware cap not support SIMD Dot Product, hwcap: 0x" << hwcap;
      is_support_ = false;
    }
#endif
  }

  ~OptimizeModule() {
#ifdef ENABLE_ARM64
    if (optimized_op_handler_ != nullptr) {
      dlclose(optimized_op_handler_);
    }
#endif
  }

 public:
  static OptimizeModule *GetInstance() {
    static OptimizeModule opt_module;
    return &opt_module;
  }

  int OpenLibrary(const char *sdot_lib_path = nullptr) {
    std::lock_guard cur_lock_guard(lock);
    if (!is_support_) {
      MS_LOG(ERROR) << "sdot feature is not supported in this device";
      return mindspore::lite::RET_NOT_SUPPORT;
    }
    if (this->optimized_op_handler_ != nullptr) {
      MS_LOG(ERROR) << "sdot library is already opened";
      return mindspore::lite::RET_ERROR;
    }
#ifdef ENABLE_ARM64
    if (sdot_lib_path == nullptr) {
      optimized_op_handler_ = dlopen(OPTIMIZE_SHARED_LIBRARY_PATH, RTLD_LAZY);
    } else {
      optimized_op_handler_ = dlopen(sdot_lib_path, RTLD_LAZY);
    }
    if (optimized_op_handler_ == nullptr) {
      MS_LOG(INFO) << "Open sdot shared library failed: " << dlerror();
      return mindspore::lite::RET_ERROR;
    }
#endif
    return mindspore::lite::RET_OK;
  }

  void *optimized_op_handler() {
    std::lock_guard cur_lock_guard(lock);
    return this->optimized_op_handler_;
  }

 private:
  void *optimized_op_handler_ = nullptr;
  bool is_support_ = false;
  std::mutex lock;
};

class Float16Module {
 private:
  Float16Module() {
#ifdef ENABLE_ARM64
    int hwcap_type = 16;
    uint32_t hwcap = getHwCap(hwcap_type);
    if (hwcap & HWCAP_FPHP) {
      MS_LOG(INFO) << "Hardware cap support FP16, hwcap: 0x" << hwcap;
      is_support_ = true;
    } else {
      MS_LOG(INFO) << "Hardware cap not support FP16, hwcap: 0x" << hwcap;
      is_support_ = false;
    }
#endif
  }

  ~Float16Module() {
#ifdef ENABLE_ARM64
    if (this->float16_op_handler_ != nullptr) {
      dlclose(this->float16_op_handler_);
    }
#endif
  }

 public:
  static Float16Module *GetInstance() {
    static Float16Module fp16_module;
    return &fp16_module;
  }

  int OpenLibrary(const char *fp16_lib_path = nullptr) {
    std::lock_guard cur_lock_guard(lock);
    if (!is_support_) {
      MS_LOG(ERROR) << "fp16 feature is not supported in this device";
      return mindspore::lite::RET_NOT_SUPPORT;
    }
    if (this->float16_op_handler_ != nullptr) {
      MS_LOG(ERROR) << "fp16 library is already opened";
      return mindspore::lite::RET_ERROR;
    }
#ifdef ENABLE_ARM64
    if (fp16_lib_path == nullptr) {
      float16_op_handler_ = dlopen(FLOAT16_SHARED_LIBRARY_PATH, RTLD_LAZY);
    } else {
      float16_op_handler_ = dlopen(fp16_lib_path, RTLD_LAZY);
    }
    if (float16_op_handler_ == nullptr) {
      MS_LOG(INFO) << "Open fp16 shared library failed: " << dlerror();
      return mindspore::lite::RET_ERROR;
    }
#endif
    return mindspore::lite::RET_OK;
  }

  void *float16_op_handler() {
    std::lock_guard cur_lock_guard(lock);
    return this->float16_op_handler_;
  }

 private:
  void *float16_op_handler_ = nullptr;
  bool is_support_ = false;
  std::mutex lock;
};

#endif  // MINDSPORE_LITE_NNACL_OPTIMIZED_KERNEL_H_
