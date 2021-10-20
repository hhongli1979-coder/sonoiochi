/**
 * Copyright 2021 Huawei Technologies Co., Ltd

 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at

 * http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_COMMON_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_COMMON_H_

/// \note This header file contains common header files and some inlines used by
/// both client and server side codes. Do not put code that is not common here.
/// There are client and server specific header files.

#include <grpcpp/grpcpp.h>
#include <string>
#include "minddata/dataset/engine/cache/de_tensor_generated.h"
#include "proto/multi_device_queue_grpc.grpc.pb.h"
#include "proto/multi_device_queue_grpc.pb.h"

namespace mindspore {
namespace dataset {
/// \brief FetchRow request will switch to use shared memory method (if supported
/// on the platform) when the amount of bytes sent is greater than the following number.
/// For too small amount, we won't get any benefit using shared memory method because we need
/// two rpc requests to use shared memory method.
constexpr static int32_t kMDQLocalByPassThreshold = 64 * 1024;
/// \brief A flag used by FetchRow request (server side) reply to indicate if the data is
/// inline in the protobuf.
constexpr static uint32_t kMDQDataIsInSharedMemory = 1;
/// \brief The default unix socket file path
const char kMDQDefaultUnixSocketFilePath[] = "/tmp/mindspore";
/// \brief Generate the unix socket file we use on both client/server side given a tcp/ip port number
/// \param port
/// \return unix socket url
inline std::string PortToMultiDeviceQueueUnixSocketPath(int port) {
  return kMDQDefaultUnixSocketFilePath + std::string("/multi_device_queue_server_p") + std::to_string(port);
}

}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_COMMON_H_
