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
#include "minddata/dataset/core/shared_memory_queue.h"

#include <string>

#include "minddata/dataset/core/global_context.h"
#include "minddata/dataset/core/type_id.h"
#include "minddata/dataset/util/status.h"

namespace mindspore {
namespace dataset {
SharedMemoryQueue::SharedMemoryQueue(key_t key) : key_(key), shm_id_(-1), shm_addr_(nullptr), shm_size_(0), release_flag_(true) {}

SharedMemoryQueue::~SharedMemoryQueue() {
  if (release_flag_) {
    auto rc = ReleaseCurrentShm();
    if (rc.IsError()) {
      MS_LOG(ERROR) << rc.ToString();
    }
  }
}

Status SharedMemoryQueue::FromTensorRow(const TensorRow &in_row) {
  // calculate the size of the shared memory
  uint64_t request_shm_size = 0;
  RETURN_IF_NOT_OK(CalculateShmSize(in_row, request_shm_size));

  // update the shm
  RETURN_IF_NOT_OK(UpdateShmBySize(request_shm_size));

  // Serialize the TensorRow
  RETURN_IF_NOT_OK(Serialize(in_row));

  return Status::OK();
}

Status SharedMemoryQueue::ToTensorRow(TensorRow &out_row, const int &shm_id, const uint64_t &shm_size) {
  if (shm_id_ != shm_id) {
    // detach the old shm
    if (shm_id_ != -1) {
      std::stringstream ss;
      ss << shm_addr_;
      if (shmdt(shm_addr_) == -1) {
        RETURN_STATUS_UNEXPECTED("shmdt shm_addr: " + ss.str() + " error. Errno: " + std::to_string(errno));
      }
      shm_size_ = 0;
      shm_addr_ = nullptr;
      shm_id_ = -1;
    }

    // attach the new shm
    shm_id_ = shm_id;
    shm_addr_ = shmat(shm_id_, nullptr, 0);
    if (shm_addr_ == nullptr) {
      RETURN_STATUS_UNEXPECTED("shmat shm_id: " + std::to_string(shm_id_) + " error. Errno: " + std::to_string(errno));
    }
    shm_size_ = shm_size;
  }
  RETURN_IF_NOT_OK(Deserialize(out_row));
  return Status::OK();
}

Status SharedMemoryQueue::ToTensorRowWithNoCopy(TensorRow &out_row) {
  // TODO: create TensorRow with shared memory without copy
  return Status::OK();
}

void SharedMemoryQueue::UpdateReleaseFlag(bool flag) { release_flag_ = flag; }

key_t SharedMemoryQueue::GetKey() { return key_; }

int SharedMemoryQueue::GetShmID() { return shm_id_; }

uint64_t SharedMemoryQueue::GetShmSize() { return shm_size_; }

Status SharedMemoryQueue::ReleaseCurrentShm() {
  std::stringstream ss;
  ss << std::this_thread::get_id();
  if (shm_addr_ != nullptr) {
    // detach the shm
    std::stringstream ss;
    ss << shm_addr_;
    if (shmdt(shm_addr_) == -1) {
      RETURN_STATUS_UNEXPECTED("shmdt shm_addr: " + ss.str() + " error. Errno: " + std::to_string(errno));
    }
    MS_LOG(INFO) << "Detach shared memory: " << shm_addr_ << ", size: " << shm_size_ << ", thread id: " << ss.str() << " successfully.";
    shm_size_ = 0;
    shm_addr_ = nullptr;
  }
  

  // del the shm
  if (shm_id_ != -1) {
    if (shmctl(shm_id_, IPC_RMID, NULL) == -1) {
      RETURN_STATUS_UNEXPECTED("shmctl shm_id: " + std::to_string(shm_id_) + " error. Errno: " + std::to_string(errno));
    }
    MS_LOG(INFO) << "Delete shared memory with shm_id: " << std::to_string(shm_id_) << ", thread id: " << ss.str() << " successfully.";
    shm_id_ = -1;
  }

  return Status::OK();
}

Status SharedMemoryQueue::CreateShmBySize(const uint64_t &size) {
  if (shm_addr_ != nullptr) {
    RETURN_IF_NOT_OK(ReleaseCurrentShm());
  }

  shm_id_ = shmget(key_, size, IPC_CREAT | IPC_EXCL | 0600);
  if (shm_id_ == -1) {
    RETURN_STATUS_UNEXPECTED("shmget key: " + std::to_string(key_) + " error. Errno: " + std::to_string(errno));
  }

  shm_addr_ = shmat(shm_id_, nullptr, 0);
  if (shm_addr_ == nullptr) {
    RETURN_STATUS_UNEXPECTED("shmat shm_id: " + std::to_string(shm_id_) + " error. Errno: " + std::to_string(errno));
  }
  shm_size_ = size;

  std::stringstream ss;
  ss << std::this_thread::get_id();
  MS_LOG(INFO) << "Create new shared memory with shm_id: " << std::to_string(shm_id_) << ", size: "
               << std::to_string(shm_size_) << ", thread id: " << ss.str() << " successfully.";
  return Status::OK();
}

Status SharedMemoryQueue::UpdateShmBySize(const uint64_t &size) {
  // no need to create new shm
  if (shm_size_ >= size) {
    return Status::OK();
  }

  // release the old shm
  RETURN_IF_NOT_OK(ReleaseCurrentShm());

  // create new shm
  RETURN_IF_NOT_OK(CreateShmBySize(size));

  return Status::OK();
}

Status SharedMemoryQueue::CalculateShmSize(const TensorRow &in_row, uint64_t &size) {
  size = 0;
  size += 4;                              // the size of tensor in the TensorRow
  for (auto &item : in_row) {
    size += 4;                            // the type of the tensor
    size += 4 + 4 * item->shape().Size();  // the size of shape bytes
    size += 4;                            // the data type of the tensor
    // TODO the python_array_ or python_dict_
    size += sizeof(uint64_t) + (item->data_end_ - item->data_);
  }
  return Status::OK();
}

Status SharedMemoryQueue::Serialize(const TensorRow &in_row) {
  uint64_t offset = 0;
  auto tensor_row_size = in_row.size();
  int ret_code = memcpy_s((char *)shm_addr_ + offset, 4, &tensor_row_size, 4);
  CHECK_FAIL_RETURN_UNEXPECTED(ret_code == EOK, "memcpy_s the size of TensorRow failed.");
  offset += 4;

  for (auto &item : in_row) {
    // TODO: the python_array_ or python_dict_
    uint32_t tensor_summary_type = 0;
    ret_code = memcpy_s((char *)shm_addr_ + offset, 4, &tensor_summary_type, 4);
    CHECK_FAIL_RETURN_UNEXPECTED(ret_code == EOK, "memcpy_s the type of Tensor failed.");
    offset += 4;

    // copy the TensorShape
    auto tensor_shape_size = item->shape().Size();
    ret_code = memcpy_s((char *)shm_addr_ + offset, 4, &tensor_shape_size, 4);
    CHECK_FAIL_RETURN_UNEXPECTED(ret_code == EOK, "memcpy_s the size of Tensor's shape failed.");
    offset += 4;

    for (auto &shape : item->shape().AsVector()) {
      ret_code = memcpy_s((char *)shm_addr_ + offset, 4, &shape, 4);
      CHECK_FAIL_RETURN_UNEXPECTED(ret_code == EOK, "memcpy_s the shape of Tensor's shape[i] failed.");
      offset += 4;
    }

    // copy the DataType
    auto tensor_data_type = (uint32_t)item->type().value();
    ret_code = memcpy_s((char *)shm_addr_ + offset, 4, &tensor_data_type, 4);
    CHECK_FAIL_RETURN_UNEXPECTED(ret_code == EOK, "memcpy_s the data type of Tensor failed.");
    offset += 4;

    MS_LOG(ERROR) << "gzj ---- shape: " << item->shape() << ", type: " << item->type() << ", len: " << item->data_end_ - item->data_ << ", tensor_data_type: " << tensor_data_type;

    // copy the data
    uint64_t data_len = item->data_end_ - item->data_;
    ret_code = memcpy_s((char *)shm_addr_ + offset, 8, &data_len, 8);
    CHECK_FAIL_RETURN_UNEXPECTED(ret_code == EOK, "memcpy_s the size of Tensor's data failed.");
    offset += 8;

    ret_code = memcpy_s((char *)shm_addr_ + offset, data_len, item->data_, data_len);
    CHECK_FAIL_RETURN_UNEXPECTED(ret_code == EOK, "memcpy_s the data type of Tensor failed.");
    offset += data_len;
  }

  return Status::OK();
}

Status SharedMemoryQueue::Deserialize(TensorRow &in_row) {
  uint64_t offset = 0;
  uint32_t *row_size = (uint32_t *)((char *)shm_addr_ + offset);
  offset += 4;

  for (int i=0; i<*row_size; i++) {
    // TODO: the python_array_ or python_dict_
    /* gzj ++++
    uint32_t *tensor_summary_type = (uint32_t *)((char *)shm_addr_ + offset);
    */
    offset += 4;

    // copy the TensorShape
    uint32_t *shape_dims = (uint32_t *)((char *)shm_addr_ + offset);
    offset += 4;

    std::vector<dsize_t> shape;
    std::transform((uint32_t *)((char *)shm_addr_ + offset), (uint32_t *)((char *)shm_addr_ + offset + (*shape_dims) * 4),
                   std::back_inserter(shape), [](int x) { return x; });
    offset += (*shape_dims) * 4;
    TensorShape tensor_shape(shape);

    // copy the DataType
    uint32_t *data_type= (uint32_t *)((char *)shm_addr_ + offset);
    offset += 4;
    DataType tensor_type(DataType::Type((uint8_t)(*data_type)));

    // copy the data
    uint64_t *data_len = (uint64_t *)((char *)shm_addr_ + offset);
    offset += 8;

    // TODO: maybe create from shm memory without copy
    std::shared_ptr<Tensor> output_tensor;
    MS_LOG(ERROR) << "row_size: " << *row_size << ", shape_dims: " << *shape_dims << ", *data_type:" << *data_type << ", shm_add_: " << shm_addr_ << ", offset: " << offset << ", data_len: " << *data_len << ", shape: " << tensor_shape << ", type: " << tensor_type;
    RETURN_IF_NOT_OK(Tensor::CreateFromMemory(tensor_shape, tensor_type, (unsigned char *)shm_addr_ + offset, *data_len, &output_tensor));
    in_row.push_back(output_tensor);
    offset += *data_len;
  }

  return Status::OK();
}
}  // namespace dataset
}  // namespace mindspore
