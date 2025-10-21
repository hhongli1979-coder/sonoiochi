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

#ifndef MINDSPORE_TOOLS_ERROR_HANDLER_ERROR_HANDLER_H_
#define MINDSPORE_TOOLS_ERROR_HANDLER_ERROR_HANDLER_H_
#include <memory>
#include <map>
#include <string>
#include <vector>
#include "include/backend/visible.h"
#include "include/backend/kernel_graph.h"
#include "utils/ms_context.h"
#include "ir/tensor.h"

using FuncGetRecentErrMsg = std::function<const char *()>;

namespace mindspore {
namespace tools {

struct FuncInfo {
  const char *caller_file;
  int caller_line;
  const char *caller_func;
  std::string api_msg;
};

enum class UCEError : int {
  kNoneError = 0,
  kDeviceMemError,
  kHbmMultBitEccError,
  kCommOpRetryFailError,
  kForceStopError,
  kUnknownError
};

// class MS_CORE_API UCEException {
//  public:
//   static UCEException &GetInstance();
//   static uint64_t ExtractUceTime(const char *error_msg);
//   bool get_has_throw_error() const { return force_stop_flag_ || get_uce_flag() || is_reboot_node_; }

//   void set_force_stop_flag(bool flag) { force_stop_flag_ = flag; }
//   bool get_force_stop_flag() const { return force_stop_flag_; }

//   bool get_uce_flag() const { return uce_error_type_ != UCEError::kNoneError; }
//   bool get_hcce_flag() const { return uce_error_type_ == UCEError::kCommOpRetryFailError; }
//   void clear_uce_error() { uce_error_type_ = UCEError::kNoneError; }

//   void set_reboot_node(bool flag) { is_reboot_node_ = flag; }
//   bool is_reboot_node() const { return is_reboot_node_; }
//   void set_is_arf(bool flag) { is_arf_ = flag; }
//   bool is_arf() const { return is_arf_; }
//   bool enable_arf();
//   void set_rebuild_group_flag(bool flag) { rebuild_group_ = flag; }
//   bool rebuild_group_flag() const { return rebuild_group_; }
//   bool check_rootinfo_clean_flag() const { return had_clean_; }
//   bool need_clean_rootinfo() const { return clean_rootinfo_; }
//   void set_rootinfo_clean_flag(bool flag) { had_clean_ = flag; }

//   void CheckUceARFEnv() {
//     if (init_) {
//       return;
//     }
//     static std::string tftEnv = common::GetEnv("MS_ENABLE_TFT");
//     if (tftEnv.empty()) {
//       init_ = true;
//       return;
//     }
//     const std::string optARF = "ARF:1";
//     const std::string optRSC = "RSC:1";
//     if (tftEnv.find(optARF) != std::string::npos) {
//       arf_env_ = true;
//       clean_rootinfo_ = true;
//       MS_LOG(WARNING) << "ARF enabled.";
//     }
//     if (tftEnv.find(optRSC) != std::string::npos) {
//       clean_rootinfo_ = true;
//       MS_LOG(WARNING) << "RSC enabled.";
//     }
//     init_ = true;
//   }
//   void set_uce_occur_time(uint64_t time) { uce_occur_time_ = time; }
//   uint64_t get_uce_occur_time() { return uce_occur_time_; }

//   void ProcessApiUceError(const FuncInfo &fn_info, int error_code, const FuncGetRecentErrMsg &fn_get_recent_err_msg,
//                           UCEError error_type, bool throw_exception = false);

//   void ProcessUceError(const FuncInfo &fn_info, int error_code, const FuncGetRecentErrMsg &fn_get_recent_err_msg,
//                        UCEError error_type);

//   void SetGraphPipelineCompiled(bool value) { is_graph_pipeline_compiled_ = value; }

//   const char *GetUceErrorMsg() const {
//     if (uce_error_type_ == UCEError::kDeviceMemError) {
//       return "UCEError error occurs when execute, error_code=507053";
//     } else if (uce_error_type_ == UCEError::kHbmMultBitEccError) {
//       return "UCEError error occurs when execute, error_code=507054";
//     } else if (uce_error_type_ == UCEError::kCommOpRetryFailError) {
//       return "HCCEError error occurs when execute";
//     } else if (uce_error_type_ == UCEError::kNoneError) {
//       return "No uce error occurs.";
//     } else {
//       return "Unknown error occurs.";
//     }
//   }

//   const char *GetForceStopErrorMsg() const { return "ForceStopError error occurs when execute"; }

//  private:
//   UCEException() = default;
//   ~UCEException() = default;
//   DISABLE_COPY_AND_ASSIGN(UCEException)
//   bool arf_env_{false};

//   bool force_stop_flag_{false};
//   bool is_reboot_node_{false};
//   bool is_arf_{false};
//   bool rebuild_group_{false};
//   bool had_clean_{false};
//   bool clean_rootinfo_{false};  // TODO
//   // bool init_{false};
//   uint64_t uce_occur_time_{0};
//   UCEError uce_error_type_{UCEError::kNoneError};
//   bool is_graph_pipeline_compiled_{false};
// };

class BACKEND_COMMON_EXPORT ErrorHandler {
 public:
  static ErrorHandler &GetInstance();

  ErrorHandler() = default;
  virtual ~ErrorHandler() = default;
  // disable copy constructor and the assignment operator
  ErrorHandler(const ErrorHandler &) = delete;
  ErrorHandler &operator=(const ErrorHandler &) = delete;

  void ProcessApiError(const FuncInfo &fn_info, int error_code, const FuncGetRecentErrMsg &fn_get_recent_err_msg,
                       UCEError error_type, bool throw_exception = false);

  void ProcessError(const FuncInfo &fn_info, int error_code, const FuncGetRecentErrMsg &fn_get_recent_err_msg,
                    UCEError error_type);

  const char *GetUceErrorMsg() const {
    if (uce_error_type_ == UCEError::kDeviceMemError) {
      return "UCEError error occurs when execute, error_code=507053";
    } else if (uce_error_type_ == UCEError::kHbmMultBitEccError) {
      return "UCEError error occurs when execute, error_code=507054";
    } else if (uce_error_type_ == UCEError::kCommOpRetryFailError) {
      return "HCCEError error occurs when execute";
    } else if (uce_error_type_ == UCEError::kNoneError) {
      return "No uce error occurs.";
    } else {
      return "Unknown error occurs.";
    }
  }

  const char *GetForceStopErrorMsg() const { return "ForceStopError error occurs when execute"; }

  void SaveConstants(const std::vector<KernelGraphPtr> &graphs);
  const ValuePtr &GetConstant(const AnfNodePtr &node);
  void Clear();

  bool GetForceStopFlag() const { return force_stop_flag_; }
  void SetForceStopFlag(bool val) { force_stop_flag_ = val; }

  static uint64_t ExtractUceTime(const char *error_msg);
  bool HasThrownError() const { return force_stop_flag_ || GetUceFlag() || is_reboot_node_; }

  bool GetUceFlag() const { return uce_error_type_ != UCEError::kNoneError; }
  bool GetHcceFlag() const { return uce_error_type_ == UCEError::kCommOpRetryFailError; }
  void ClearUCEError() { uce_error_type_ = UCEError::kNoneError; }

  void SetRebootNode(bool flag) { is_reboot_node_ = flag; }
  bool IsRebootNode() const { return is_reboot_node_; }
  void SetIsArf(bool flag) { is_arf_ = flag; }
  bool IsArf() const { return is_arf_; }
  void SetRebuildGroupFlag(bool flag) { rebuild_group_ = flag; }
  bool GetRebuildGroupFlag() const { return rebuild_group_; }
  bool GetRootinfoCleanFlag() const { return had_clean_; }
  void SetRootinfoCleanFlag(bool flag) { had_clean_ = flag; }
  // bool need_clean_rootinfo() const { return clean_rootinfo_; } // TODO(fanrui)
  void SetUceOccurTime(uint64_t time) { uce_occur_time_ = time; }
  uint64_t GetUceOccurTime() { return uce_occur_time_; }

 private:
  // save constant values for uce scenario, for constant tensor device memory may be corrupted
  std::map<AnfNodePtr, ValuePtr> const_values_{};
  bool force_stop_flag_{false};
  bool is_reboot_node_{false};
  bool is_arf_{false};
  bool rebuild_group_{false};
  bool had_clean_{false};
  // bool clean_rootinfo_{false};  // TODO(fanrui)
  // bool init_{false};
  uint64_t uce_occur_time_{0};
  UCEError uce_error_type_{UCEError::kNoneError};
};

// Parameter snapshot manager
class BACKEND_COMMON_EXPORT SnapshotMgr {
 public:
  static std::shared_ptr<SnapshotMgr> GetInstance(const std::string &device);
  static std::map<std::string, std::shared_ptr<SnapshotMgr>> &GetInstanceMap();
  static bool Register(const std::string &name, const std::shared_ptr<SnapshotMgr> &instance);
  static void Clear();

  SnapshotMgr() = default;
  virtual ~SnapshotMgr() = default;
  // disable copy constructor and the assignment operator
  SnapshotMgr(const SnapshotMgr &) = delete;
  SnapshotMgr &operator=(const SnapshotMgr &) = delete;

  bool IsSavingSnapshot() const { return is_saving_snapshot_; }
  void SetSavingSnapshot(bool val) { is_saving_snapshot_ = val; }

  std::map<std::string, tensor::TensorPtr> &GetSavedParams() { return saved_params_; }

  int LastSaveStep() const { return last_save_step_; }
  void SaveLastSaveStep(int val) { last_save_step_ = val; }

  bool IsSnapshotValid() { return last_save_step_ > 0; }

  void Reset() {
    last_save_step_ = 0;
    saved_params_.clear();
  }

 protected:
  // whether is in the progress of copying parameters from device to host
  bool is_saving_snapshot_ = false;

  std::map<std::string, tensor::TensorPtr> saved_params_;
  int last_save_step_ = 0;
};

using SnapshotMgrPtr = std::shared_ptr<SnapshotMgr>;
}  // namespace tools
}  // namespace mindspore

#define SNAPSHOT_MANAGER_REG(NAME, CLAZZ)         \
  static bool g_SnapshotMgr_##NAME##_reg_result = \
    mindspore::tools::SnapshotMgr::Register(NAME, std::make_shared<CLAZZ>())

#endif  // MINDSPORE_TOOLS_ERROR_HANDLER_ERROR_HANDLER_H_
