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

#ifndef MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_SERVER_H_
#define MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_SERVER_H_

#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_grpc_server.h"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "minddata/dataset/engine/multi_device_queue/multi_device_queue_shared_memory.h"
#include "minddata/dataset/util/queue.h"
#include "minddata/dataset/util/service.h"
#include "minddata/dataset/util/services.h"
#include "minddata/dataset/util/system_pool.h"
#include "minddata/dataset/util/task_manager.h"

namespace mindspore {
namespace dataset {
/// \brief A server which provides MultiDeviceQueueServer services.
class MultiDeviceQueueServer : public Service {
 public:
  constexpr static int32_t kClientTimeoutThresholdInSec = 30;
  constexpr static int32_t kRequestTimeoutThresholdInSec = 300;

  friend class Services;
  class Builder {
   public:
    Builder() : num_workers_(32), port_(50053), shared_memory_sz_in_gb_(4) {}

    /// \brief Getter functions
    int32_t getNumWorkers() const { return num_workers_; }
    int32_t getPort() const { return port_; }
    int32_t getSharedMemorySzInGb() const { return shared_memory_sz_in_gb_; }
    std::vector<int32_t> getDeviceIds() const { return device_ids_; }

    Builder &SetNumWorkers(int32_t n) {
      num_workers_ = n;
      return *this;
    }
    Builder &SetPort(int32_t p) {
      port_ = p;
      return *this;
    }
    Builder &SetSharedMemorySizeInGB(int32_t sz) {
      shared_memory_sz_in_gb_ = sz;
      return *this;
    }
    Builder &SetDeviceIds(std::vector<int32_t> device_ids) {
      device_ids_ = device_ids;
      return *this;
    }

    Status SanityCheck() {
      if (shared_memory_sz_in_gb_ <= 0) {
        RETURN_STATUS_UNEXPECTED("Shared memory size (in GB unit) must be positive");
      }
      if (num_workers_ <= 0) {
        RETURN_STATUS_UNEXPECTED("Number of parallel workers must be positive");
      }
      if (device_ids_.empty()) {
        RETURN_STATUS_UNEXPECTED("Need to provide device ids");
      }
      for (int32_t device_id : device_ids_) {
        if (device_id < 0 || device_id > 8)
          RETURN_STATUS_UNEXPECTED("Device id " + std::to_string(device_id) + "must be in range (0..8).");
      }
      return Status::OK();
    }

    Status CreateUnixSocketDirectory() {
      // Create the common path for all users
      Path unix_socket_path = Path(kMDQDefaultUnixSocketFilePath);
      RETURN_IF_NOT_OK(unix_socket_path.CreateCommonDirectories());
      return Status::OK();
    }

    Status IpcResourceCleanup() {
      int err;
      auto unix_socket = PortToMultiDeviceQueueUnixSocketPath(port_);
      SharedMemory::shm_key_t shm_key = PortToMultiDeviceQueueFtok(port_, &err);
      // We are expecting the unix path doesn't exist.
      if (shm_key == (key_t)-1) {
        return Status::OK();
      }
      // Attach to the shared memory which we expect don't exist
      SharedMemory mem(shm_key);
      Status rc = mem.Attach();
      if (rc.IsError()) {
        return Status::OK();
      } else {
        RETURN_IF_NOT_OK(mem.Detach());
      }
      int32_t num_attached;
      RETURN_IF_NOT_OK(mem.GetNumAttached(&num_attached));
      if (num_attached == 0) {
        // Stale shared memory from last time.
        // Remove both the memory and the socket path
        RETURN_IF_NOT_OK(mem.Destroy());
        Path p(unix_socket);
        (void)p.Remove();
      } else {
        // Server is already up.
        std::string errMsg = "MultiDeviceQueue queue server is already up and running";
        // We return a duplicate error. The main() will intercept
        // and output a proper message
        return Status(StatusCode::kMDDuplicateKey, errMsg);
      }
      return Status::OK();
    }

    void Print(std::ostream &out) const {
      out << "Summary of the multi device queue server configuration\n"
          << "Number of parallel workers: " << getNumWorkers() << "\n"
          << "Tcp/ip port: " << getPort() << "\n"
          << "Shared memory size (in GB): " << getSharedMemorySzInGb() << "\n"
          << "Device ids: \n";
      std::vector<int32_t> device_ids = getDeviceIds();
      for (int32_t device_id : device_ids) out << device_id << " ";
      out << "\n";
    }

    friend std::ostream &operator<<(std::ostream &out, const Builder &bld) {
      bld.Print(out);
      return out;
    }

    Status Build() {
      RETURN_IF_NOT_OK(SanityCheck());
      RETURN_IF_NOT_OK(CreateUnixSocketDirectory());
      // Check if the shared memory.
      RETURN_IF_NOT_OK(IpcResourceCleanup());
      std::call_once(init_instance_flag_, [&]() -> Status {
        auto &svcManager = Services::GetInstance();
        RETURN_IF_NOT_OK(svcManager.AddHook(&instance_, num_workers_, port_, shared_memory_sz_in_gb_, device_ids_));
        return Status::OK();
      });
      return Status::OK();
    }

   private:
    int32_t num_workers_;
    int32_t port_;
    int32_t shared_memory_sz_in_gb_;
    std::vector<int32_t> device_ids_;
  };
  MultiDeviceQueueServer(const MultiDeviceQueueServer &) = delete;
  MultiDeviceQueueServer &operator=(const MultiDeviceQueueServer &) = delete;
  MultiDeviceQueueServer(MultiDeviceQueueServer &&) = delete;
  MultiDeviceQueueServer &operator=(MultiDeviceQueueServer &) = delete;
  Status DoServiceStart() override;
  Status DoServiceStop() override;
  ~MultiDeviceQueueServer() { (void)ServiceStop(); }
  explicit MultiDeviceQueueServer(int32_t num_workers, int32_t port, int32_t share_memory_sz_in_gb,
                                  std::vector<int32_t> device_ids)
      : num_workers_(num_workers),
        port_(port),
        shared_memory_sz_in_gb_(share_memory_sz_in_gb),
        global_shutdown_(false),
        device_ids_(device_ids),
        num_clients_(0) {
    for (size_t i = 0; i < device_ids_.size(); i++) {
      device_id_to_que_idx_[device_ids[i]] = i;
    }
  }

  static MultiDeviceQueueServer &GetInstance() { return *instance_; }

  /// \brief For the current demonstration, a multi device queue client contacts server using a Queue.
  /// \param rq
  /// \return Status object
  Status PushRequest(MultiDeviceQueueServerRequest *rq) {
    RETURN_UNEXPECTED_IF_NULL(rq);
    RETURN_IF_NOT_OK(request_q_->Add(rq));
    return Status::OK();
  }

  /// \brief Called by the multi device queue op, push a row to the queue associated with a device
  /// \param row Shared pointer to a TensorRow
  /// \param device_id Which device we want to push to
  /// \return Status object
  Status PushRowToDevice(std::shared_ptr<TensorRow> row, int32_t device_id) {
    RETURN_UNEXPECTED_IF_NULL(row);
    RETURN_IF_NOT_OK(CheckDeviceId(device_id));
    RETURN_IF_NOT_OK(rows_q_->operator[](device_id_to_que_idx_[device_id])->Add(row));
    return Status::OK();
  }

  /// \brief Called by the multi device queue op, push an EOE to each device
  /// \return Status object
  Status PushEOEToDevices() {
    for (int32_t device_id : device_ids_) {
      std::shared_ptr<TensorRow> eoe = std::make_shared<TensorRow>(TensorRow::kFlagEOE);
      RETURN_IF_NOT_OK(rows_q_->operator[](device_id_to_que_idx_[device_id])->Add(eoe));
    }
    return Status::OK();
  }

  /// \brief Called by the multi device queue op, push an EOF to each device
  /// \return Status object
  Status PushEOFToDevices() {
    for (int32_t device_id : device_ids_) {
      std::shared_ptr<TensorRow> eof = std::make_shared<TensorRow>(TensorRow::kFlagEOF);
      RETURN_IF_NOT_OK(rows_q_->operator[](device_id_to_que_idx_[device_id])->Add(eof));
    }
    return Status::OK();
  }

  /// \\brief Kick off server threads. Return immediately after kicking off the threads.
  Status Run();

  /// \brief A proper shutdown of the server
  /// \return Status object
  Status GlobalShutdown();

  /// \brief Monitor the number of activate clients.
  /// Server will exit if: 1) there is no activate clients or 2) there is no new requests in a while.
  Status MonitorClients();

  /// \brief Monitor incoming new requests.
  /// Server will exit if: 1) there is no activate clients or 2) there is no new requests in a while.
  Status MonitorRequests();

 private:
  static std::once_flag init_instance_flag_;
  static MultiDeviceQueueServer *instance_;
  std::shared_ptr<Queue<MultiDeviceQueueServerRequest *>> request_q_;
  std::shared_ptr<MultiDeviceQueueServerGreeter> comm_layer_;
  TaskGroup vg_;
  int32_t num_workers_;
  int32_t port_;
  int32_t shared_memory_sz_in_gb_;
  std::vector<int32_t> device_ids_;
  std::unordered_map<int32_t, size_t> device_id_to_que_idx_;
  std::atomic<bool> global_shutdown_;
  std::unique_ptr<MultiDeviceQueueSharedMemory> shm_;
  std::shared_ptr<QueueList<std::shared_ptr<TensorRow>>> rows_q_;
  std::atomic<int32_t> num_clients_;

  /// \brief An internal helper function to check if the device_id is illegal.
  /// The device_id must belong to the device_ids_ provided when constructing the server.
  /// \param device_id The device_id to be checked.
  /// return An unexpected status if the device id is illegal.
  Status CheckDeviceId(int32_t device_id);

  /// \brief Entry point for all internal server threads.
  /// return Status object
  Status ServerRequest(int32_t worker_id);

  /// \brief Entry point for all grpc threads.
  /// \return Status object
  Status RpcRequest(int32_t worker_id);

  /// \brief Internal function to handle kFreeSharedBlock requests
  /// \param rq Pointer to the request protobuf
  /// \return Status object
  Status FreeSharedMemory(RequestData *rq);

  /// \brief Internal function to handle kFetchRow requests
  /// \param rq Pointer to the request protobuf
  /// \param reply Pointer to the reply protobuf
  /// \return Status object
  Status FetchRow(RequestData *rq, ReplyData *reply);

  /// \brief Internal function to handle kInterrupted requests
  /// \param rq Pointer to the request protobuf
  /// \return Status object
  Status InterruptClients(RequestData *rq);

  /// \brief Internal function to handle kConnect requests
  /// \param rq Pointer to the request protobuf
  /// \return Status object
  Status Connect(RequestData *rq);

  /// \brief Internal function to handle kConnectReset requests
  /// \param rq Pointer to the request protobuf
  /// \return Status object
  Status ConnectReset(RequestData *rq);

  inline void StatusToReply(const Status &rc, ReplyData *reply) {
    reply->set_rc(static_cast<int32_t>(rc.StatusCode()));
    reply->set_msg(rc.ToString());
  }

  /// \brief This returns where we attach to the shared memory.
  /// Some gRPC requests will ask for a shared memory block, and
  /// we can't return the absolute address as this makes no sense
  /// in the client. So instead we will return an address relative
  /// to the base address of the shared memory where we attach to.
  /// \return Base address of the shared memory.
  const void *SharedMemoryBaseAddr() const { return shm_->SharedMemoryBaseAddr(); }
};
}  // namespace dataset
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_MINDDATA_DATASET_ENGINE_MULTI_DEVICE_QUEUE_SERVER_H_
