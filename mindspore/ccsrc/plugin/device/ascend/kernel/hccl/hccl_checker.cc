/**
* Copyright 2023 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/hccl/hccl_checker.h"

#include <cmath>
#include <limits>
#include <fstream>
#include "external/acl/acl_rt.h"

#include "include/common/utils/utils.h"
#include "include/common/utils/parallel_context.h"
#include "include/common/utils/comm_manager.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "plugin/device/ascend/kernel/hccl/hcom_util.h"

namespace mindspore {
namespace kernel {
namespace {
inline int64_t SizeToLong(size_t u) {
  if (u > static_cast<size_t>((std::numeric_limits<int64_t>::max)())) {
    MS_LOG(EXCEPTION) << "The size_t value(" << u << ") exceeds the maximum value of int64_t.";
  }
  return static_cast<int64_t>(u);
}

template<typename T>
void Check(void *data, uint32_t count) {
  T *base_addr = reinterpret_cast<T *>(data);
  T max_float = std::numeric_limits<T>::max() / 8;
  for (size_t i = 0; i < count; ++i) {
    auto element = *(base_addr + i);
    if (std::isnan(element)) {
      MS_LOG(ERROR) << "Contain nan, hccl index " << i;
    }
    if (std::isinf(element)) {
      MS_LOG(ERROR) << "Contain inf, hccl index " << i;
    }
    if (element > max_float) {
      MS_LOG(WARNING) << "May overflow " << element << " hccl index " << i;
    }
  }
}

std::string GetDumpPath() {
  uint32_t rank_id = 0;
  auto inst = parallel::ParallelContext::GetInstance();
  MS_EXCEPTION_IF_NULL(inst);
  if (inst->parallel_mode() != parallel::kStandalone) {
    if (!CommManager::GetInstance().GetRankID(kHcclWorldGroup, &rank_id)) {
      MS_LOG(WARNING) << "Get rank id failed, now using the default value 0.";
    }
  }

  auto ms_om_path = common::GetEnv("MS_OM_PATH");
  std::string path;
  const auto kSuffix = "/node_dump";
  if (ms_om_path.empty()) {
    MS_LOG(WARNING) << "The environment variable 'MS_OM_PATH' is not set, the files of node dump will save to the "
                    << "process local path, as ./rank_id/node_dump/...";
    path = "./rank_" + std::to_string(rank_id) + kSuffix;
  } else {
    path = ms_om_path + "/rank_" + std::to_string(rank_id) + kSuffix;
  }
  return path;
}

std::optional<std::string> GetRealPath(const char *path) {
  if (path == nullptr) {
    MS_LOG(ERROR) << "Input path is nullptr";
    return std::nullopt;
  }

  char real_path[PATH_MAX] = {0};
#if defined(_WIN32) || defined(_WIN64)
  std::string new_path = FileUtils::UTF_8ToGB2312(path);
  if (new_path.length() >= PATH_MAX || _fullpath(real_path, new_path.data(), PATH_MAX) == nullptr) {
    MS_LOG(ERROR) << "Get realpath failed, path[" << path << "]";
    return std::nullopt;
  }
#else
  if (strlen(path) >= PATH_MAX || realpath(path, real_path) == nullptr) {
    MS_LOG(ERROR) << "Get realpath failed, path[" << path << "]";
    return std::nullopt;
  }
#endif
  return std::string(real_path);
}

bool DumpToFile(const std::string &filename, const void *data, size_t len) {
  if (filename.empty() || data == nullptr || len == 0) {
    MS_LOG(ERROR) << "Incorrect parameter.";
    return false;
  }

  auto realpath = GetRealPath(filename.c_str());
  if (!realpath.has_value()) {
    MS_LOG(ERROR) << "Get real path failed.";
    return false;
  }
  std::ofstream fout;
  fout.open(realpath.value(), std::ios::binary | std::ios::out);
  if (!fout.is_open()) {
    MS_LOG(ERROR) << "Open file " << realpath.value() << " fail.";
    return false;
  }
  (void)fout.write(reinterpret_cast<const char *>(data), SizeToLong(len));
  fout.close();
  return true;
}
}
void HcclChecker::CheckHcclData(void *addr, uint64_t hccl_count, HcclDataType data_type) {
  static size_t g_ar_index = 0;
  // sync all stream
  device::ascend::AscendStreamMng::GetInstance().SyncAllStreams();
  // copy device to host
  uint32_t total_size;
  HcomUtil::GetHcomTypeSize(data_type, &total_size);
  auto host_data = std::vector<uint8_t>(total_size);

  auto ret = aclrtMemcpy(host_data.data(), total_size, addr, total_size, ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != RT_ERROR_NONE) {
    MS_LOG(ERROR) << "SyncDeviceToHost: aclrtMemcpy mem size[" << total_size << "] fail, ret[" << ret << "]";
    return;
  }

  auto dump_path = GetDumpPath();
  DumpToFile(dump_path + "AllReduce" + std::to_string(g_ar_index++), host_data.data(), total_size);

  // convert data and check
  if (data_type == HCCL_DATA_TYPE_FP32) {
    Check<float>(host_data.data(), hccl_count);
  } else if (data_type == HCCL_DATA_TYPE_INT32) {
    Check<int32_t>(host_data.data(), hccl_count);
  } else if (data_type == HCCL_DATA_TYPE_INT8) {
    Check<int8_t>(host_data.data(), hccl_count);
  } else {
    MS_LOG(ERROR) << "Not support hccl data type " << data_type;
  }
}
}  // namespace kernel
}  // namespace mindspore
