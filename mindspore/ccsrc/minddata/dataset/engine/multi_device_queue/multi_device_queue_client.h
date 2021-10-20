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
#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_CLIENT_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_CLIENT_H_

#include <atomic>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "minddata/dataset/core/config_manager.h"
#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_grpc_client.h"
#include "minddata/dataset/util/cond_var.h"
#include "minddata/dataset/util/lock.h"
#include "minddata/dataset/util/queue_map.h"
#include "minddata/dataset/util/task_manager.h"
#include "minddata/dataset/util/wait_post.h"

#ifdef ENABLE_TDTQUE
#include "minddata/dataset/engine/tdt/tdt_plugin.h"
#endif

namespace mindspore {
namespace dataset {
/// \brief A MultiDeviceQueueClient is a bridge between a MultiDeviceQueueServer and a device.
/// All communications are through a MultiDeviceQueueClient.
/// When running, it will constantly fetching new rows from the MultiDeviceQueueServer.
class MultiDeviceQueueClient {
 public:
  friend class MultiDeviceQueueBatchFetchRequest;

  /// \brief A builder to help creating a MultiDeviceQueueClient object
  class Builder {
   public:
    Builder();

    ~Builder() = default;

    /// \brief Parse input arguments and set up the corresponding member variables
    /// \param argc total number of arguments
    /// \param argv each of the arguments in char*
    /// \return Builder object itself
    Builder &ParseArgs(int argc, char **argv) {
      if (argc == 6) {
        this->SetHostname(std::string(argv[1]));
        this->SetPort(std::atoi(argv[2]));
        this->SetDeviceId(std::atoi(argv[3]));
        this->SetQueueName(std::string(argv[4]));
        this->SetSendEpochEnd(static_cast<bool>(std::atoi(argv[5])));
      }
      return *this;
    }
    /// \brief Setter function to set device id (a client corresponds to a particular device)
    /// \param device_id
    /// \return Builder object itself
    Builder &SetDeviceId(int32_t device_id) {
      device_id_ = std::move(device_id);
      return *this;
    }
    /// \brief Setter function to set queue_name
    /// \param queue_name
    /// \return Builder object itself
    Builder &SetQueueName(std::string queue_name) {
      queue_name_ = std::move(queue_name);
      return *this;
    }
    /// \brief Setter function to set rpc hostname
    /// \param host
    /// \return Builder object itself
    Builder &SetHostname(std::string host) {
      hostname_ = std::move(host);
      return *this;
    }

    /// \brief Setter function to set tcpip port
    /// \param port
    /// \return Builder object itself.
    Builder &SetPort(int32_t port) {
      port_ = port;
      return *this;
    }

    /// \brief Setter function to set send_epoch_end
    /// \param send_epoch_end
    /// \return Builder object itself.
    Builder &SetSendEpochEnd(bool send_epoch_end) {
      send_epoch_end_ = send_epoch_end;
      return *this;
    }

    /// Getter functions
    const std::string &GetHostname() const { return hostname_; }
    int32_t GetPort() const { return port_; }
    int32_t GetDeviceId() const { return device_id_; }

    Status SanityCheck();

    Status Build(std::shared_ptr<MultiDeviceQueueClient> *out);

   private:
    std::string hostname_;
    int32_t port_;
    int32_t device_id_;
    std::string queue_name_;
    bool send_epoch_end_;
  };

  /// \brief Constructor
  /// \param hostname rpc hostname
  /// \param port rpc port
  /// \param device_id the device id that this client is binding to
  /// \param queue_name the name of the tdt queue that this client is binding to
  /// \param send_epoch_end whether to send eoe rows
  MultiDeviceQueueClient(std::string hostname, int32_t port, int32_t device_id, std::string queue_name,
                         bool send_epoch_end);

  /// \brief Destructor
  ~MultiDeviceQueueClient();

  /// \brief Fetch one tensor row from the MultiDeviceQueueServer.
  /// \param out A TensorRow.
  /// \return return code
  Status GetRow(TensorRow *out) const;

  /// \brief Push one tensor row to the device via the TDT channel.
  /// \param row The const reference to a tensor row
  /// \return Status object
  Status PushRow(const TensorRow &row);

  /// \brief Signal the server that this client has been interrupted.
  /// \return Status object
  Status Interrupted();

  /// \brief Connect to the server and the shared memory.
  /// Each client must first call this function before issuing any requests to the server.
  /// \return Status object
  Status Init();

  /// \brief Run the main loop. Never return until error or eof reached
  /// \return Status object
  Status Run();

  /// \brief A print method typically used for debugging
  /// \param out The output stream to write output to
  void Print(std::ostream &out) const;

  /// \brief Stream output operator overload
  /// \return the output stream must be returned
  friend std::ostream &operator<<(std::ostream &out, const MultiDeviceQueueClient &cc) {
    cc.Print(out);
    return out;
  }

  /// \brief Return the base memory address if we attach to any shared memory.
  auto SharedMemoryBaseAddr() const { return comm_->SharedMemoryBaseAddr(); }

  /// Getter functions
  int32_t GetDeviceId() const { return device_id_; }

 private:
  // Each client must be associated with a device
  int32_t device_id_;
  // Comm layer
  mutable std::shared_ptr<MultiDeviceQueueClientGreeter> comm_;
  bool local_bypass_;
  std::string queue_name_;
  bool send_epoch_end_;
  TaskGroup vg_;
  bool connected_;

#ifdef ENABLE_TDTQUE
  std::shared_ptr<TdtPlugin> tdtInstancePtr_;
#endif
  bool is_profiling_enabled_;
};
}  // namespace dataset
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_CLIENT_H_
