/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "utils/ms_exception.h"
#include <string>
namespace mindspore {
namespace {
constexpr char kStrUceTimeBegin[] = "time us=";
constexpr size_t kStrUceTimeBeginLen = sizeof(kStrUceTimeBegin) - 1;
constexpr char kStrUceTimeEnd[] = ".[FUNC:ProcHBMRas]";
}  // namespace

MsException &MsException::Instance() {
  static MsException instance{};
  return instance;
}

StaticAnalysisException &StaticAnalysisException::Instance() {
  static StaticAnalysisException instance{};
  return instance;
}

UCEException &UCEException::GetInstance() {
  static UCEException instance{};
  return instance;
}

void UCEException::ProcessUceError(const FuncInfo &fn_info, FuncGetLastError fn_get_last_error,
                                   FuncGetRecentErrMsg fn_get_recent_err_msg,
                                   const std::function<UCEError(int)> &fn_get_error_type, bool is_throw_exception) {
  if (!IsEnableUCE()) {
    return;
  }
  if (fn_info.ret_val == 0) {
    return;
  }
  if (fn_get_last_error == nullptr) {
    return;
  }

  auto error_code = fn_get_last_error(kGetLastErrorThreadLevel0);
  std::string api_func = fn_info.api_func;
  if (api_func == "aclrtProcessReport" || api_func == "acltdtReceiveTensor") {
    MS_LOG(INFO) << "Call ascend api <" << api_func << "> in <" << fn_info.caller_func << "> at " << fn_info.caller_file
                 << ":" << fn_info.caller_line << " failed, error code [" << error_code << "].";
  } else {
    MS_LOG(ERROR) << "Call ascend api <" << api_func << "> in <" << fn_info.caller_func << "> at "
                  << fn_info.caller_file << ":" << fn_info.caller_line << " failed, error code [" << error_code << "].";
  }
  auto uce_error_type = fn_get_error_type(error_code);
  if (uce_error_type == UCEError::kHbmMultBitEccError && fn_get_recent_err_msg != nullptr) {
    set_uce_occur_time(ExtractUceTime(fn_get_recent_err_msg()));
  }
  if ((uce_error_type == UCEError::kDeviceMemError || uce_error_type == UCEError::kHbmMultBitEccError) &&
      !HasThrowError()) {
    uce_error_type_ = uce_error_type;
    if (is_throw_exception) {
      MS_LOG(EXCEPTION) << GetErrorMsg();
    } else {
      MS_LOG(ERROR) << GetErrorMsg();
    }
  } else if (uce_error_type_ == UCEError::kForceStopError) {
    uce_error_type_ = uce_error_type;
    MS_LOG(ERROR) << GetErrorMsg();
  }
}

// extract UCE occurs time from string "HBM MULTI BIT ECC, Uncorrectable ECC, device_id=3,
// event_id=0x80e01801, time us=67672363666.[FUNC:ProcHBMRas][FILE:stars_engine.cc]"
uint64_t UCEException::ExtractUceTime(const char *error_msg) {
  if (error_msg == nullptr) {
    return 0;
  }
  std::string message = error_msg;
  auto idx_begin = message.find(kStrUceTimeBegin);
  if (idx_begin == std::string::npos) {
    return 0;
  }
  auto idx_end = message.find(kStrUceTimeEnd, idx_begin);
  if (idx_end == std::string::npos) {
    return 0;
  }
  auto decimal_str = message.substr(idx_begin + kStrUceTimeBeginLen, idx_end - idx_begin - kStrUceTimeBeginLen);
  try {
    return std::stoull(decimal_str);
  } catch (std::logic_error const &ex) {
    MS_LOG(ERROR) << "Convert decimal string " << decimal_str << " to uint64_t value failed.";
    return 0;
  }
}

bool UCEException::IsEnableUCE() {
  static bool is_enable_uce = []() {
    auto tftEnv = common::GetEnv("MS_ENABLE_TFT");
    constexpr std::string_view optUCE = "UCE:1";
    if (!tftEnv.empty() && (tftEnv.find(optUCE) != std::string::npos)) {
      MS_LOG(WARNING) << "UCE enabled.";
      return true;
    }
    return false;
  }();
  return is_enable_uce;
}

std::string UCEException::GetErrorMsg() {
  if (uce_error_type_ == UCEError::kDeviceMemError) {
    return "UCEError error occurs when execute, error_code=507053";
  } else if (uce_error_type_ == UCEError::kHbmMultBitEccError) {
    return "UCEError error occurs when execute, error_code=507054";
  } else if (uce_error_type_ == UCEError::kForceStopError) {
    return "ForceStopError error occurs when execute.";
  } else {
    MS_LOG(EXCEPTION) << (uce_error_type_ == UCEError::kNoneError ? "No" : "Unknown") << " uce error occurs.";
  }
}

std::string UCEException::GetErrorType() {
  if (uce_error_type_ == UCEError::kDeviceMemError) {
    return "UCE_DEVICE_MEM";
  } else if (uce_error_type_ == UCEError::kHbmMultBitEccError) {
    return "UCE_HBM_MULTI_BIT_ECC";
  } else if (uce_error_type_ == UCEError::kForceStopError) {
    return "ForceStop";
  } else {
    MS_LOG(EXCEPTION) << (uce_error_type_ == UCEError::kNoneError ? "No" : "Unknown") << " uce error occurs.";
  }
}
}  // namespace mindspore
