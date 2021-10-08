/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_client_handle.h"
#include <sys/ipc.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <iomanip>
#include <fstream>
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_grpc_client.h"

namespace mindspore {
namespace dataset {
void MDQClientHandle::exit() { _exit(-1); }

Status MDQClientHandle::find_client_bin(std::string *path) {
  std::string map_path = "/proc/self/maps";
  std::ifstream file(map_path);
  CHECK_FAIL_RETURN_UNEXPECTED(file.is_open(), "Cannot find /proc/self/map");
  std::string str;
  std::string lib_path;
  while (getline(file, str)) {
    if (str.find("_c_dataengine") != std::string::npos) {
      std::istringstream iss(str);
      lib_path = "";
      iss >> lib_path >> lib_path >> lib_path >> lib_path >> lib_path >> lib_path;
      if (lib_path.empty()) {
        file.close();
        RETURN_STATUS_UNEXPECTED("Could not find " + std::string(kBinary) + " bin file.");
      }
      break;
    }
  }
  file.close();

  std::string canonical_path;
  canonical_path.resize(400);  // PATH_MAX is large. This value should be big enough for our use.
  // Some lower level OS library calls are needed here to determine the binary path.
  if (realpath(lib_path.data(), canonical_path.data()) == nullptr) {
    std::stringstream ss;
    ss << "Failed to identify DE library path: " + std::to_string(errno) << ": " << strerror(errno) << std::endl;
  }
  canonical_path.resize(strlen(canonical_path.data()));
  int last_seperator = canonical_path.find_last_of('/');
  if (last_seperator == std::string::npos) {
    std::stringstream ss;
    ss << "Canonical path can't locate / " << canonical_path << std::endl;
    RETURN_STATUS_UNEXPECTED(ss.str());
  }
  // truncate the binary name so we are left with the absolute path of the DE library
  canonical_path.resize(last_seperator + 1);
  *path = canonical_path + "bin/" + std::string(kBinary);
  return Status::OK();
}
Status MDQClientHandle::Start() {
  std::string path;
  RETURN_IF_NOT_OK(find_client_bin(&path));
  MS_LOG(INFO) << "Path to client code " + path;
  pid_ = fork();
  if (pid_ == 0) {
    // Child. We will call another binary but with different (hidden) parameters.
    // The parent process is waiting on a wait post. Any error we hit here we must interrupt the
    // parent process

    std::vector<std::string> string_args = {std::string(kBinary),       host_,       std::to_string(port_),
                                            std::to_string(device_id_), queue_name_, send_epoch_end_ ? "1" : "0"};
    std::vector<char *> argv_temp;
    std::transform(string_args.begin(), string_args.end(), std::back_inserter(argv_temp),
                   [](const std::string &arg) -> char * { return const_cast<char *>(arg.data()); });
    argv_temp.push_back(nullptr);
    char **argv = argv_temp.data();

    // Invoke the binary.
    (void)execv(path.data(), argv);
    MS_LOG(ERROR) << "Unable to exec. Errno = " + std::to_string(errno) << ": " << strerror(errno);
    exit();
  } else if (pid_ > 0) {
    MS_LOG(INFO) << "TDT client process to device" << (device_id_) << " and queue_name " << (queue_name_)
                 << " has been created with process id: " << pid_;
  } else {
    std::string errMsg = "Failed to fork TDT client process" + std::to_string(errno);
    RETURN_STATUS_UNEXPECTED(errMsg);
  }
  return Status::OK();
}

Status MDQClientHandle::prepare_clients() {
  // change executable's permissions.
  std::string path;
  RETURN_IF_NOT_OK(find_client_bin(&path));
  MS_LOG(INFO) << "Path to client code " + path;
  if (chmod(path.data(), S_IEXEC) == -1) {
    std::string err_str = "Change file mode failed," + path;
    return Status(StatusCode::kMDUnexpectedError, err_str);
  }
  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
