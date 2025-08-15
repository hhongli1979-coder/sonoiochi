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
#include <signal.h>
#include <sys/types.h>
#include <netinet/in.h>
#include <unordered_map>
#include <list>
#include <algorithm>
#include <fstream>
#include "include/common/utils/anfalgo.h"
#include "include/backend/distributed/collective/collective_manager.h"
#include "plugin/res_manager/ascend/hccl_adapter/hccl_adapter.h"
#include "utils/convert_utils_base.h"
#include "utils/ms_utils.h"

namespace mindspore {
namespace device {
namespace ascend {
namespace {
// check exception in every 2s
constexpr int64_t kQueryFrequency = 2000;
constexpr int kWidth = 6;
constexpr int kIndent = 2;

static size_t GetCurrentTime() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
    .count();
}

static std::string GetCurrentTimeWithMs(bool for_file) {
  auto now = std::chrono::system_clock::now();
  auto now_time_t = std::chrono::system_clock::to_time_t(now);
  auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;

  std::tm tm = *std::localtime(&now_time_t);
  std::ostringstream oss;
  if (for_file) {
    oss << std::put_time(&tm, "%Y%m%d%H%M%S") << std::setfill('0') << std::setw(kWidth) << now_ms.count();
  } else {
    oss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S") << std::setfill('0') << std::setw(kWidth) << now_ms.count();
  }
  return oss.str();
}
}  // namespace

std::mutex HcclWatchDogHandler::status_map_mutex_;
std::unordered_map<std::string, nlohmann::json> HcclWatchDogHandler::status_map_;
bool HcclWatchDogManager::watchdog_ = true;
bool HcclWatchDogManager::ccae_ = true;

HcclWorkEvent::HcclWorkEvent() {}
HcclWorkEvent::~HcclWorkEvent() {}
HcclWorkEvent::HcclWorkEvent(const CNodePtr &kernel, void *stream)
    : start_event_(ACL_EVENT_CAPTURE_STREAM_PROGRESS), end_event_(ACL_EVENT_CAPTURE_STREAM_PROGRESS) {
  op_type_ = common::AnfAlgo::GetCNodeName(kernel);
  full_name_ = kernel->fullname_with_scope();
  group_name_ = common::AnfAlgo::GetNodeAttr<std::string>(kernel, kAttrGroup);
  start_event_.set_record_stream(stream);
  end_event_.set_record_stream(stream);
}

HcclWorkEvent &HcclWorkEvent::operator=(const HcclWorkEvent &other) {
  if (this != &other) {
    this->op_type_ = other.op_type_;
    this->full_name_ = other.full_name_;
    this->group_name_ = other.group_name_;
    this->seq_ = other.seq_;
    this->status_ = other.status_;
  }
  return *this;
}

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
  json_obj["op_name"] = full_name_;
  json_obj["pg_id"] = group_name_;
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

void HcclWatchDogManager::AddHcclWorkEvent(std::unique_ptr<HcclWorkEvent> &&event) {
  if (!ccae_) {
    MS_LOG(WARNING) << "No need watch dog, return!";
    return;
  }
  auto handle = handles_.begin();
  auto g_name = event->group_name();
  while (handle != handles_.end()) {
    if (handle->second != nullptr && handle->second->group_name() == g_name) {
      handle->second->AddHcclWorkEvent(std::move(event));
      return;
    }
    handle++;
  }
  MS_LOG(WARNING) << "No watch dog handler found, group name: " << event->group_name();
}

bool HcclWatchDogManager::CheckStatusSaveEnable() { return ccae_; }

bool HcclWatchDogManager::Enable() {
  static auto enable = ([]() -> bool {
    const auto enable = common::GetEnv("MS_ENABLE_THM");
    MS_LOG(INFO) << "MS_ENABLE_THM: " << enable;
    watchdog_ = enable.find("hccl_watchdog:0") == std::string::npos;
    ccae_ = enable.find("ccae:1") == std::string::npos;
    return watchdog_ || ccae_;
  })();
  return enable;
}

bool HcclWatchDogManager::InitHandler(const std::string &name) {
  auto it = handles_.find(name);
  if (it != handles_.end() && it->second != nullptr) {
    return it->second->Initialize();
  }
  return false;
}

void HcclWatchDogManager::DestroyHandlerByName(const std::string &name) {
  auto it = handles_.find(name);
  if (it != handles_.end() && it->second != nullptr) {
    MS_LOG(INFO) << "Destroy watch dog thread by group name: " << name;
    it->second->Terminate();
    while (!it->second->exit()) {
      MS_LOG(DEBUG) << "Wait check finish, group name:" << name;
    }
    handles_.erase(it);
    MS_LOG(INFO) << "Destroy watch dog thread by group name: " << name << " success";
  }
}

HcclWatchDogManager::~HcclWatchDogManager() { handles_.clear(); }

HcclWatchDogHandler::~HcclWatchDogHandler() {
  MS_LOG(DEBUG) << "HcclWatchDogHandler destructor start";
  if (HcclWatchDogManager::CheckStatusSaveEnable()) {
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
  rank_size_ = distributed::collective::CollectiveManager::instance()->global_rank_size();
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
  if (exception_) {
    MS_LOG(WARNING) << "Already has an exception";
    return;
  }
  MS_LOG(DEBUG) << "Hcom Monitor checking for hcom: " << hcom_ << ", group name: " << group_name_
                << ", rank id: " << rank_id_;
  auto ret = hccl::HcclAdapter::GetInstance().HcclWatchdogThread(hcom_, error_info, disable);
  if (!ret) {
    exception_.store(true, std::memory_order_acq_rel);
  }
}

void HcclWatchDogHandler::Terminate() { terminate_.store(true, std::memory_order_acq_rel); }

void HcclWatchDogHandler::DoProcess() {
  std::string error_info;
  auto last_record_time = GetCurrentTime();
  while (!terminate_.load()) {
    MS_LOG(DEBUG) << "Start check watch dog thread in every " << kQueryFrequency << "ms .";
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
      break;
    }
    if (exception_) {
      MS_LOG(ERROR) << "HcclWatchDog thread got hccl error,rank: " << rank_id_ << ", group name:" << group_name_
                    << ",details : " << error_info;
      return;
    }
  }
}

void HcclWatchDogHandler::WatchDogProcess() {
  MS_LOG(INFO) << "WatchDogProcess start, rank id: " << rank_id_ << ", group name: " << group_name_;
  DoProcess();
  if (HcclWatchDogManager::CheckStatusSaveEnable()) {
    RecordHcclStatus(true);
  }
  if (!HcclWatchDogManager::CheckStatusSaveEnable()) {
    MS_LOG(ERROR) << "Try to kill this process by SIGTERM. Node:" << common::GetEnv(distributed::kEnvWorkerIp);
    (void)killpg(getpid(), SIGTERM);
  }
  exit_.store(true, std::memory_order_acq_rel);
  MS_LOG(INFO) << "Watchdog thread for group:" << group_name_ << " execute end.";
}

const std::string &HcclWatchDogHandler::SavePath() {
  static auto path = ([]() -> std::string { return common::GetEnv("CCAE_SAVE_PATH", "/tmp"); })();
  return path;
}

const uint32_t HcclWatchDogHandler::GetStatusSaveInterval() {
  static auto interval = ([]() -> uint32_t {
    return static_cast<uint32_t>(std::stoul(common::GetEnv("CCAE_SAVE_INTERVAL", "30"))) * 1000;
  })();
  return interval;
}

void HcclWatchDogHandler::AddHcclWorkEvent(std::unique_ptr<HcclWorkEvent> &&event) {
  event->SetSeq(seq_.fetch_add(1, std::memory_order_relaxed));
  std::lock_guard<std::mutex> lock(event_list_mutex_);
  event_list_.push_back(std::move(event));
}

void HcclWatchDogHandler::UpdateHcclStatus() {
  if (worker_event_updated_) {
    status_map_[group_name_] = current_event_.ToJson(comm_ids_, rank_size_);
    worker_event_updated_ = false;
  }
}

bool HcclWatchDogHandler::RecordHcclStatus(bool is_end) {
  if (!HcclWatchDogManager::CheckStatusSaveEnable()) {
    return false;
  }
  std::lock_guard<std::mutex> lock(status_map_mutex_);

  static auto cur_record_time = GetCurrentTimeWithMs(false);
  static auto scheduler_host = common::GetEnv("MS_SCHED_HOST", "127.0.0.1");
  static auto node_ip = common::GetEnv(distributed::kEnvWorkerIp);
  static auto snap = GetCurrentTimeWithMs(true);
  static std::string record_file = SavePath() + "/" + "ms_hccl_status_" + std::to_string(rank_id_) + "_" +
                                   scheduler_host + "_" + std::to_string(device_id_) + "_" +
                                   std::to_string(rank_size_) + "_" + std::to_string(getpid()) + "_" + snap + ".json";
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
  json_obj["global_pg_end_time"] = is_end ? GetCurrentTimeWithMs(false) : cur_record_time;
  json_obj["is_master"] = scheduler_host == node_ip;
  json_obj["node_ip"] = node_ip;
  json_obj["global_rank"] = rank_id_;
  json_obj["local_rank"] = device_id_;
  json_obj["exception_message"] = err_message_;
  ofs << json_obj.dump(kIndent) << std::endl;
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
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
