/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/transformer_boost/atb_boost_builder.h"

#include "plugin/device/ascend/hal/hardware/ge_device_res_manager.h"
#include "utils/ms_utils.h"
#include "utils/dlopen_macro.h"

namespace mindspore::kernel {
AtbBoostBuilder::AtbBoostBuilder() : BoostBaseBuilder("ATB_BOOST") { Initialize(); }

AtbBoostBuilder::~AtbBoostBuilder() {}

void AtbBoostBuilder::Initialize() {
  // load atb adapter so when called atb boost
  atb_boost_lib_name_ = device::ascend::GetCurrentDir() + "/ascend/libms_atb_boost.so";
  std::string err_msg = "";
#ifndef _WIN32
  lib_ptr_ = dlopen(atb_boost_lib_name_.c_str(), RTLD_LAZY);
  err_msg = GetDlErrorMsg();
#else
  lib_ptr_ = LoadLibrary(atb_boost_lib_name_.c_str());
  err_msg = std::to_string(GetLastError());
#endif
  if (lib_ptr_ == nullptr) {
    MS_LOG(EXCEPTION) << "Loading " + atb_boost_lib_name_ + " failed. Error: " + err_msg;
  }
}

void AtbBoostBuilder::Finalize() {
  MS_EXCEPTION_IF_NULL(lib_ptr_);

#ifndef _WIN32
  if (dlclose(lib_ptr_) != 0) {
    MS_LOG(EXCEPTION) << "Closing " + atb_boost_lib_name_ + " handle failed. Error: " + GetDlErrorMsg();
  }
#else
  if (!FreeLibrary(reinterpret_cast<HINSTANCE__ *>(lib_ptr_))) {
    MS_LOG(EXCEPTION) << "Closing " + atb_boost_lib_name_ + " handle failed. Error: " + std::to_string(GetLastError());
  }
#endif
}

std::shared_ptr<BoostBaseModel> AtbBoostBuilder::BuildModel(const std::string &model_name) {
  return kernel::Factory<kernel::BoostBaseModel>::Instance().Create(model_name);
}

static std::shared_ptr<BoostBaseBuilder> CreateAtbBoostModel() { return std::make_shared<AtbBoostBuilder>(); }

MS_KERNEL_FACTORY_REG_BY_CREATOR(BoostBaseBuilder, ATB_BOOST, CreateAtbBoostModel);
}  // namespace mindspore::kernel
