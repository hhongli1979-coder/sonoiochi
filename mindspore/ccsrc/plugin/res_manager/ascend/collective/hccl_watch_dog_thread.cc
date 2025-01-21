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

#include "plugin/res_manager/ascend/collective/hccl_watch_dog_thread.h"
#include <ifaddrs.h>
#include <netdb.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unordered_map>
#include <list>
#include <algorithm>
#include <fstream>
#include "include/backend/distributed/collective/collective_manager.h"
#include "plugin/res_manager/ascend/hccl_adapter/hccl_adapter.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/kernel/hccl/hccl_kernel.h"
#include "utils/convert_utils_base.h"
#include "utils/ms_context.h"
#include "utils/ms_exception.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace {
// check exception in every 2s
constexpr int64_t kQueryFrequency = 2000;
}  // namespace

std::mutex HcclWatchDogHandler::status_map_mutex_;
std::unordered_map<std::string, nlohmann::json> HcclWatchDogHandler::status_map_;

static size_t GetCurrentTime() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
    .count();
}

static bool IsLocalIP(const std::string &ip_to_check) {
  struct ifaddrs *ifaddr_list;
  bool is_local = false;

  // get all network interfaces
  if (getifaddrs(&ifaddr_list) == -1) {
    MS_LOG(ERROR) << "Failed to get network interfaces";
    return false;
  }

  //  loop all network interfaces
  for (auto ifa = ifaddr_list; ifa != nullptr; ifa = ifa->ifa_next) {
    if (ifa->ifa_addr == nullptr) {
      continue;
    }

    // check ipv4 address
    if (ifa->ifa_addr->sa_family == AF_INET) {
      constexpr int kMaxHostLength = 256;
      char host[kMaxHostLength];
      auto addr = (struct sockaddr_in *)ifa->ifa_addr;

      // convert ip address to string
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

HcclWorkEvent::HcclWorkEvent() {}

HcclWorkEvent::HcclWorkEvent(const CNodePtr &kernel, kernel::KernelMod *kernel_mod, void *stream)
    : start_event_(ACL_EVENT_CAPTURE_STREAM_PROGRESS), end_event_(ACL_EVENT_CAPTURE_STREAM_PROGRESS) {
  auto prim = common::AnfAlgo::GetCNodePrimitive(kernel);
  MS_EXCEPTION_IF_NULL(prim);
  auto hccl_mod_ptr = dynamic_cast<kernel::HcclKernel *>(kernel_mod);
  MS_EXCEPTION_IF_NULL(hccl_mod_ptr);
  std::string op_type = prim->name();
  auto group_name = hccl_mod_ptr->GetGroupName();
  op_type_ = op_type;
  pg_id_ = group_name;
  start_event_.set_record_stream(stream);
  end_event_.set_record_stream(stream);
  start_time_ = GetCurrentTime();
}

HcclWorkEvent &HcclWorkEvent::operator=(const HcclWorkEvent &other) {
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
    std::stringstream ss;
    // [1,2,3] => "1,2,3"
    for (size_t i = 0; i < comm_ids.size(); ++i) {
      if (i > 0) {
        ss << ",";
      }
      ss << comm_ids[i];
    }
    json_obj["comm_ids"] = ss.str();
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

void HcclWatchDogManager::DestroyHandlerByName(const std::string &name) {
  for (const auto &handle : handles_) {
    // cppcheck-suppress useStlAlgorithm
    if (handle != nullptr && handle->group_name() == name) {
      MS_LOG(INFO) << "Destroy watch dog thread by group name: " << name;
      while (!handle->can_stop(true)) {
        MS_LOG(DEBUG) << "Wait watch dog thread exit before destroy hcom.";
      }
      handle->Terminate();
      while (!handle->exit()) {
        MS_LOG(DEBUG) << "Wait check finish, group name:" << name;
      }
      break;
    }
  }
}

HcclWatchDogManager::~HcclWatchDogManager() { handles_.clear(); }

HcclWatchDogHandler::~HcclWatchDogHandler() {
  MS_LOG(DEBUG) << "HcclWatchDogHandler destructor start";
  if (CheckHcclEvents()) {
    RecordHcclStatus(true);
  }
  terminate_.store(true, std::memory_order_acq_rel);
  if (thread_.joinable()) {
    thread_.join();
  }
  MS_LOG(INFO) << "HcclWatchDogHandler thread exit, rank id: " << rank_id_ << ", group name: " << group_name_;
}

HcclWatchDogHandler::HcclWatchDogHandler(uint32_t rank_id, uint32_t device_id, const std::string &group_name,
                                         HcclComm hcom, const std::vector<uint32_t> &group_ranks) {
  rank_id_ = rank_id;
  device_id_ = device_id;
  group_name_ = group_name;
  hcom_ = hcom;
  global_rank_size_ = distributed::collective::CollectiveManager::instance()->global_rank_size();
  comm_ids_ = group_ranks;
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
  std::unique_lock<std::mutex> lock(mutex_);
  can_stop_.store(false, std::memory_order_acq_rel);
  auto ret = hccl::HcclAdapter::GetInstance().HcclWatchdogThread(hcom_, error_info, disable);
  if (!ret) {
    std::ostringstream param_oss;
    param_oss << "HcclWatchdogThread catch an error: " << *error_info << ", rank id: " << rank_id_
              << ", group name: " << group_name_;
    auto exception_ptr = std::make_exception_ptr(std::runtime_error(param_oss.str()));
    exception_ = exception_ptr;
  }
  // could stop watchdog after check.
  can_stop_.store(true, std::memory_order_acq_rel);
}

bool HcclWatchDogHandler::can_stop(bool stop) {
  stop_request_.store(stop, std::memory_order_acq_rel);
  return can_stop_;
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
  std::string error_info;
  auto last_record_time = GetCurrentTime();
  while (!terminate_.load()) {
    MS_LOG(DEBUG) << "Start check watch dog thread in every " << kQueryFrequency << "ms .";
    if (stop_request_.load()) {
      MS_LOG(WARNING) << "Get stop request, stop watchdog check for: " << group_name_ << ", rank id: " << rank_id_;
      can_stop_.store(true, std::memory_order_acq_rel);
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(kQueryFrequency));
    error_info.clear();
    bool disable = false;
    if (CheckHcclEvents()) {
      auto now_time = GetCurrentTime();
      if (now_time - last_record_time > GetStatusSaveInterval()) {
        RecordHcclStatus(false);
        last_record_time = now_time;
      }
    }
    SetException(&error_info, &disable);
    if (!error_info.empty()) {
      err_message_ = error_info;
    }
    if (disable) {
      MS_LOG(WARNING) << "Call HcclGetCommAsyncError failed, close watchdog, group: " << group_name_;
      Terminate();
      if (CheckHcclEvents()) {
        RecordHcclStatus(true);
      }
      break;
    }
    if (exception_) {
      MS_LOG(ERROR) << "Watchdog thread got hccl error, try to stop training. rank: " << rank_id_
                    << ", group name:" << group_name_;
      DestroyHcclComm();
      Terminate();
      if (CheckHcclEvents()) {
        RecordHcclStatus(true);
      }
      HandleException();
    }
  }
  exit_.store(true, std::memory_order_acq_rel);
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

const std::string &HcclWatchDogHandler::GetStatusSavePath() {
  static auto path = ([]() -> std::string { return common::GetEnv("MS_HCCL_STATUS_SAVE_PATH", "/tmp"); })();
  return path;
}

const uint32_t HcclWatchDogHandler::GetStatusSaveInterval() {
  static auto interval = ([]() -> uint32_t {
    return static_cast<uint32_t>(std::stoul(common::GetEnv("MS_HCCL_STATUS_SAVE_INTERVAL", "30"))) * 1000;
  })();
  return interval;
}

bool HcclWatchDogHandler::IsMaster() {
  static auto master = ([]() -> bool {
    std::string scheduler_host = common::GetEnv("MS_SCHED_HOST", "127.0.0.1");
    return IsLocalIP(scheduler_host);
  })();
  return master;
}

void HcclWatchDogHandler::AddHcclWorkEvent(std::unique_ptr<HcclWorkEvent> &&event) {
  event->SetSeq(seq_.fetch_add(1, std::memory_order_relaxed));
  std::lock_guard<std::mutex> lock(event_list_mutex_);
  event_list_.push_back(std::move(event));
}

void HcclWatchDogHandler::UpdateHcclStatus() {
  if (worker_event_updated_) {
    status_map_[group_name_] = current_event_.ToJson(comm_ids_, global_rank_size_);
    worker_event_updated_ = false;
  }
}

bool HcclWatchDogHandler::RecordHcclStatus(bool is_end) {
  if (!HcclWatchDogManager::CheckStatusSaveEnable()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(status_map_mutex_);
  static auto cur_record_time = GetCurrentTime();
  static auto pid = std::to_string(getpid());
  static auto global_rank_id = std::to_string(rank_id_);
  static auto local_rank_id = std::to_string(device_id_);
  static auto global_rank_size = std::to_string(global_rank_size_);
  static auto scheduler_host = common::GetEnv("MS_SCHED_HOST", "127.0.0.1");
  static std::string record_file = GetStatusSavePath() + "/" + "ms_status_record_" + global_rank_id + "_" +
                                   scheduler_host + "_" + local_rank_id + "_" + global_rank_size + "_" + pid + "_" +
                                   std::to_string(cur_record_time) + ".json";
  UpdateHcclStatus();
  MS_LOG(WARNING) << "Start HcclWatchDogHandler::RecordHcclStatus: status_map_ size: " << status_map_.size();
  if (status_map_.empty()) {
    MS_LOG(WARNING) << "No status to record, return!";
    return false;
  }
  std::ofstream ofs(record_file);
  if (!ofs.is_open()) {
    MS_LOG(ERROR) << "Open file failed, file: " << record_file;
    return false;
  }
  std::vector<nlohmann::json> status_list;
  status_list.reserve(status_map_.size());
  std::transform(status_map_.begin(), status_map_.end(), std::back_inserter(status_list),
                 [](const auto &item) { return item.second; });
  nlohmann::json json_obj;
  json_obj["last_comm_op"] = status_list;
  json_obj["global_pg_end_time"] = is_end ? GetCurrentTime() : cur_record_time;
  json_obj["is_master"] = IsMaster();
  json_obj["exception_message"] = err_message_;
  ofs << json_obj.dump(2) << std::endl;
  ofs.close();
  MS_LOG(WARNING) << "End HcclWatchDogHandler::RecordHcclStatus: status_map_ size: " << status_map_.size();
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
      current_event_ = *(*it);
      it = event_list_.erase(it);
      worker_event_updated_ = true;
      continue;
    } else if (it->get()->CheckAndSetStartStatus()) {
      current_event_ = *(*it);
      worker_event_updated_ = true;
    }
    it++;
  }
  return true;
}

void HcclWatchDogManager::AddHcclWorkEvent(std::unique_ptr<HcclWorkEvent> &&event) {
  if (!HcclWatchDogManager::CheckStatusSaveEnable()) {
    MS_LOG(WARNING) << "No need watch dog, return!";
    return;
  }
  auto handle = handles_.begin();
  while (handle != handles_.end()) {
    if (handle->get()->group_name() == event->GetPgId()) {
      break;
    }
    handle++;
  }
  if (handle == handles_.end()) {
    MS_LOG(WARNING) << "No watch dog handler found, group name: " << event->GetPgId();
    return;
  }
  handle->get()->AddHcclWorkEvent(std::move(event));
}

bool HcclWatchDogManager::CheckStatusSaveEnable() {
  static auto enable = ([]() -> bool {
    const auto enable = common::GetEnv("MS_HCCL_STATUS_SAVE_ENABLE", "false");
    MS_LOG(DEBUG) << "MS_HCCL_STATUS_SAVE_ENABLE: " << enable;
    return enable == "true" || enable == "True" || enable == "TRUE" || enable == "1";
  })();
  return enable;
}

}  // namespace ascend
}  // namespace device
}  // namespace mindspore
