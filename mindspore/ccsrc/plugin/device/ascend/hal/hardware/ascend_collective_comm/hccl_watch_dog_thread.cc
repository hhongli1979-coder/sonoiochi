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

#include "plugin/device/ascend/hal/hardware/ascend_collective_comm/hccl_watch_dog_thread.h"
#include "plugin/device/ascend/hal/hccl_adapter/hccl_adapter.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "runtime/hardware/device_context_manager.h"
#include "utils/convert_utils_base.h"
#include "utils/ms_context.h"
#include "utils/ms_exception.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
static bool IsLocalIP(const std::string &ip_to_check) {
  struct ifaddrs *ifaddr_list;
  bool is_local = false;

  // 获取所有网络接口信息
  if (getifaddrs(&ifaddr_list) == -1) {
    MS_LOG(ERROR) << "Failed to get network interfaces";
    return false;
  }

  // 遍历所有网络接口
  for (auto ifa = ifaddr_list; ifa != nullptr; ifa = ifa->ifa_next) {
    if (ifa->ifa_addr == nullptr) {
      continue;
    }

    // 只检查IPv4地址
    if (ifa->ifa_addr->sa_family == AF_INET) {
      constexpr int kMaxHostLength = 256;
      char host[kMaxHostLength];
      auto addr = (struct sockaddr_in *)ifa->ifa_addr;

      // 将IP地址转换为字符串
      const char *ip_str = inet_ntop(AF_INET, &(addr->sin_addr), host, kMaxHostLength);
      if (ip_str != nullptr && ip_to_check == ip_str) {
        is_local = true;
        break;
      }
    }
  }

  freeifaddrs(ifaddr_list);
  return is_local;
}

HcclWorkEvent::HcclWorkEvent(const std::string &op_name, const std::string &group_name, void *stream)
  : op_type_(op_name),
    pg_id_(group_name),
    start_event_(ACL_EVENT_CAPTURE_STREAM_PROGRESS),
    end_event_(ACL_EVENT_CAPTURE_STREAM_PROGRESS),
    seq_(0) {
  start_event_.set_record_stream(stream);
  end_event_.set_record_stream(stream);
}

HcclWorkEvent& HcclWorkEvent::operator=(const HcclWorkEvent &other) {
  if (this != &other) {
    this->op_type_ = other.op_type_;
    this->pg_id_ = other.pg_id_;
    this->seq_ = other.seq_;
    this->status_ = other.status_;
  }
  return *this;
}

HcclWorkEvent::~HcclWorkEvent() {}

bool HcclWorkEvent::CheckAndSetEndStatus() {
  if (end_event_.QueryEvent()) {
    status_ = "end";
    return true;
  }
  return false;
}

bool HcclWorkEvent::CheckAndSetStartStatus() {
  if (start_event_.QueryEvent()) {
    status_ = "start";
    return true;
  }
  return false;
}

nlohmann::json HcclWorkEvent::ToJson(const std::vector<uint32_t> &comm_ids, uint32_t global_rank_size) const {
  nlohmann::json json_obj;
  json_obj["seq"] = seq_;
  json_obj["op_type"] = op_type_;
  json_obj["pg_id"] = pg_id_;
  if (comm_ids.empty() || comm_ids.size() == global_rank_size) {
    json_obj["comm_ids"] = "all";
  } else {
    json_obj["comm_ids"] = comm_ids;
  }
  json_obj["status"] = status_;
  return json_obj;
}

bool HcclWatchDogManager::InitHandler(uint32_t idx) {
  if (handles_.empty() || idx > handles_.size() || idx <= 0) {
    return false;
  }
  MS_EXCEPTION_IF_NULL(handles_[idx - 1]);
  return handles_[idx - 1]->Initialize();
}

HcclWatchDogHandler::~HcclWatchDogHandler() {
  MS_LOG(DEBUG) << "HcclWatchDogHandler destructor start";
  terminate_.store(true, std::memory_order_acq_rel);
  if (thread_.joinable()) {
    thread_.join();
  }
  MS_LOG(INFO) << "HcclWatchDogHandler thread exit, rank id: " << rank_id_ << ", group name: " << group_name_;
}

HcclWatchDogHandler::HcclWatchDogHandler(uint32_t rank_id, const std::string &group_name, HcclComm hcom) {
  rank_id_ = rank_id;
  group_name_ = group_name;
  hcom_ = hcom;
}

bool HcclWatchDogHandler::Initialize() {
  MS_LOG(INFO) << "Initialize hccl watch dog handler. rank id: " << rank_id_ << ", group name: " << group_name_;
  thread_ = std::thread(&HcclWatchDogHandler::WatchDogProcess, this);
  return true;
}

void HcclWatchDogHandler::SetException(std::string *error_info, bool *disable) {
  MS_EXCEPTION_IF_NULL(error_info);
  MS_EXCEPTION_IF_NULL(disable);
  MS_EXCEPTION_IF_NULL(hcom_);
  if (exception_ != nullptr) {
    MS_LOG(WARNING) << "Already has an exception";
    return;
  }
  MS_LOG(DEBUG) << "Watch dog checking for hcom: " << hcom_ << ", group name: " << group_name_
                << ", rank id: " << rank_id_;
  auto ret = hccl::HcclAdapter::GetInstance().HcclWatchdogThread(hcom_, error_info, disable);
  if (!ret) {
    std::ostringstream param_oss;
    param_oss << "HcclWatchdogThread catch an error: " << *error_info << ", rank id: " << rank_id_
              << ", group name: " << group_name_;
    auto exception_ptr = std::make_exception_ptr(std::runtime_error(param_oss.str()));
    std::unique_lock<std::mutex> lock(mutex_);
    exception_ = exception_ptr;
  }
}

void HcclWatchDogHandler::DestroyHcclComm() {
  std::unique_lock<std::mutex> lock(mutex_);
  MS_LOG(INFO) << "Destroy hccl comm, group name: " << group_name_ << ", rank id: " << rank_id_;
  (void)HcclCommDestroy(hcom_);
}

void HcclWatchDogHandler::HandleException() {
  if (exception_) {
    std::rethrow_exception(exception_);
  }
}

void HcclWatchDogHandler::Terminate() { terminate_.store(true, std::memory_order_acq_rel); }

void HcclWatchDogHandler::DoProcess() {
  // check exception in every 2s
  constexpr int64_t kQueryFrequency = 2000;
  std::string error_info;
  auto last_record_time = GetCurrentTime();
  while (!terminate_.load()) {
    MS_LOG(INFO) << "Start check watch dog thread in every 2s .";
    std::this_thread::sleep_for(std::chrono::milliseconds(kQueryFrequency));
    error_info.clear();
    bool disable = false;
    if (CheckHcclEvents()) {
      auto now_time = GetCurrentTime();
      if (now_time - last_record_time > GetStatusSaveInterval()) {
        RecordHcclStatus();
        last_record_time = now_time;
      }
    }
    SetException(&error_info, &disable);
    if (disable) {
      MS_LOG(WARNING) << "Call HcclGetCommAsyncError failed, close watchdog, group: " << group_name_;
      Terminate();
      CheckHcclEvents();
      RecordHcclStatus();
      break;
    }
    if (exception_) {
      MS_LOG(ERROR) << "Watchdog thread got hccl error, try to stop training. rank: " << rank_id_
                    << ", group name:" << group_name_;
      DestroyHcclComm();
      HandleException();
      CheckHcclEvents();
      RecordHcclStatus();
      Terminate();
    }
  }
}

void HcclWatchDogHandler::WatchDogProcess() {
  MS_LOG(INFO) << "WatchDogProcess start, rank id: " << rank_id_ << ", group name: " << group_name_;
  if (!(common::GetEnv(kSimulationLevel).empty() && common::UseHostCollective() &&
        !hccl::HcclAdapter::GetInstance().UseHcclCM())) {
    MS_LOG(INFO) << "No need watch dog, return!";
    return;
  }
  try {
    DoProcess();
  } catch (const std::exception &e) {
    auto msg = e.what();
    MS_LOG(ERROR) << "HcclWatchDog thread catch exception: " << msg
                  << ".\n Try to destroy all streams by watch dog thread.";
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    const auto &device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
      {kAscendDevice, ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID)});
    MS_EXCEPTION_IF_NULL(device_context);
    (void)device_context->device_res_manager_->BindDeviceToCurrentThread(false);
    AscendStreamMng::GetInstance().ForceDestroyAllStreams();
    auto exp = std::make_exception_ptr(std::runtime_error(msg));
    MsException::Instance().SetException(exp);
    
  }
  MS_LOG(INFO) << "end";
}

const std::string& HcclWatchDogHandler::GetStatusSavePath() {
  static auto path = ([]()->std::string {
    return common::GetEnv("MS_HCCL_STATUS_SAVE_PATH", "/tmp");
  })();
  return path;
}

const uint32_t HcclWatchDogHandler::GetStatusSaveInterval() {
  static auto interval = ([]()->uint32_t {
    return static_cast<uint32_t>(std::stoul(common::GetEnv("MS_HCCL_STATUS_SAVE_INTERVAL", "30"))) * 1000;
  })();
  return interval;
}

bool HcclWatchDogHandler::IsMaster() {
  static auto master = ([]()->bool {
    std::string scheduler_host = common::GetEnv("MS_SCHED_HOST", "127.0.0.1");
    return IsLocalIP(scheduler_host);
  })();
  return master;
}

size_t HcclWatchDogHandler::GetCurrentTime() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::system_clock::now().time_since_epoch()).count();
}

void HcclWatchDogHandler::AddHcclWorkEvent(std::unique_ptr<HcclWorkEvent> &&event) {
  event->set_seq(seq_.fetch_add(1, std::memory_order_relaxed));
  event->set_group_name(group_name_);
  std::lock_guard<std::mutex> lock(event_list_mutex_);
  event_list_.push_back(std::move(event));
}

void HcclWatchDogHandler::UpdateHcclStatus() {
  status_map_[group_name_] = current_event_.ToJson(comm_ids_, global_rank_size_);
}

bool HcclWatchDogHandler::RecordHcclStatus() {
  if (!HcclWatchDogManager::Che()) {
    return false;
  }
  static auto cur_record_time = std::to_string(GetCurrentTime());
  static auto pid = std::to_string(getpid());
  static auto global_rank_id = std::to_string(global_rank_id_);
  static auto local_rank_id = std::to_string(local_rank_id_);
  static auto scheduler_host = common::GetEnv("MS_SCHED_HOST", "127.0.0.1");
  static std::string record_file = GetStatusSavePath() + "/" + "ms_status_record_" + global_rank_id + "_" + scheduler_host + "_" +
      local_rank_id + "_" + pid + "_" + cur_record_time + ".json";
  std::lock_guard<std::mutex> lock(status_map_mutex_);
  UpdateHcclStatus();
  std::ofstream ofs(record_file);
  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open file failed, file: " << record_file;
    return false;
  }
  std::vector<nlohmann::json> status_list;
  for (const auto& item : status_map_) {
    status_list.push_back(item.second);
  }
  nlohmann::json json_obj;
  json_obj["last_comm_op"] = status_list;
  json_obj["global_pg_end_time"] = GetCurrentTime();
  json_obj["is_master"] = IsMaster();
  json_obj["exception_message"] = exception_message_;
  ofs << json_obj.dump(2) << std::endl;
  ofs.close();
  return true;
}

bool HcclWatchDogHandler::CheckHcclEvents() {
  if (!HcclWatchDogManager::CheckStatusSaveEnable()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(event_list_mutex_);
  if (event_list_.empty()) {
    return false;
  }
  auto it = event_list_.begin();
  while (it != event_list_.end()) {
    if (it->get()->CheckAndSetEndStatus()) {
      current_event_ = *it;
      it = event_list_.erase(it);
      continue;
    }
    else if (it->get()->CheckAndSetStartStatus()) { 
      current_event_ = *it;
    }
    it++;
  }
  return true;
}

const HcclWorkEvent* HcclWatchDogManager::GetHcclWorkEvent(const CNodePtr &kernel, KernelMod *kernel_mod, void *stream) {
  if (!HcclWatchDogManager::CheckStatusSaveEnable()) {
    return nullptr;
  }
  auto prim = common::AnfAlgo::GetCNodePrimitive(kernel);
  MS_ERROR_IF_NULL_W_RET_VAL(prim, nullptr);
  auto hccl_mod_ptr = dynamic_cast<kernel::HcclKernelMod *>(kernel_mod);
  MS_ERROR_IF_NULL_W_RET_VAL(hccl_mod_ptr, nullptr);
  auto group_name = hccl_mod_ptr->GetGroupName();
  auto handle = handles_.begin();
  while (handle != handles_.end()) {
    if (handle->get()->GetGroupName() == group_name) {
      break;
    }
    handle++;
  }
  if (handle == handles_.end()) { 
    return nullptr;
  }
  auto work_event = std::make_unique<HcclWorkEvent>(kernel, group_name);
  MS_ERROR_IF_NULL_W_RET_VAL(work_event, nullptr);
  handle->get()->AddHcclWorkEvent(std::move(work_event));
  return work_event.get();
}

bool HcclWatchDogManager::CheckStatusSaveEnable() {
  static auto enable = ([]()->bool {
    const auto enable = common::GetEnv("MS_HCCL_STATUS_SAVE_ENABLE", "false");
    return enable == "true" || enable == "True" || enable == "TRUE" || enable == "1";
  })();
  return enable;
} 

}  // namespace ascend
}  // namespace device
}  // namespace mindspore