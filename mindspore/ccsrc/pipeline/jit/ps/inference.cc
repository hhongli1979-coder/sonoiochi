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

#include "pipeline/jit/ps/inference.h"
#include "include/backend/device_address.h"

namespace mindspore {
namespace inference {
void SwapCache(const tensor::TensorPtr &host, const tensor::TensorPtr &device, const tensor::TensorPtr &block_mapping,
               const bool &device_to_host) {
  auto block_mapping_shape = block_mapping->shape();
  if (block_mapping_shape.size() != 2) {
    MS_LOG_EXCEPTION << "The shape size of Cache input mapping tensor should be 2, but got: "
                     << block_mapping_shape.size();
  }
  if (block_mapping_shape[1] != 2) {
    MS_LOG_EXCEPTION << "The second dim of CacheKernel input mapping tensor should be 2, but got: "
                     << block_mapping_shape[0];
  }

  auto in_shape = device->shape();
  auto type_byte = GetTypeByte(TypeIdToType(host->data_type()));
  size_t block_size_in_bytes = LongToSize(
    std::accumulate(in_shape.begin() + 1, in_shape.end(), SizeToLong(type_byte), std::multiplies<int64_t>()));

  uint8_t *host_ptr = reinterpret_cast<uint8_t *>(host->data_c());
  MS_EXCEPTION_IF_NULL(host_ptr);
  auto device_addr = std::dynamic_pointer_cast<device::DeviceAddress>(device->device_address());
  MS_EXCEPTION_IF_NULL(device_addr);
  uint8_t *device_ptr = reinterpret_cast<uint8_t *>(const_cast<void *>(device_addr->GetPtr()));
  MS_EXCEPTION_IF_NULL(device_ptr);

  auto block_mapping_data = reinterpret_cast<int64_t *>(block_mapping->data_c());
  for (int64_t i = 0; i < block_mapping_shape[0]; i++) {
    int64_t src_block_num = block_mapping_data[2 * i];
    int64_t dst_block_num = block_mapping_data[2 * i + 1];
    size_t src_block_offset = LongToSize(src_block_num) * block_size_in_bytes;
    size_t dst_block_offset = LongToSize(dst_block_num) * block_size_in_bytes;

    if (device_to_host) {
      device_addr->CopyDeviceToHost(host_ptr + dst_block_offset, device_ptr + src_block_offset, block_size_in_bytes);
    } else {
      device_addr->CopyHostToDevice(device_ptr + dst_block_offset, host_ptr + src_block_offset, block_size_in_bytes);
    }
  }
}

void StrideSliceCache(const tensor::TensorPtr &device, const tensor::TensorPtr &begin, const tensor::TensorPtr &end,
                      const tensor::TensorPtr &dst_index, const tensor::TensorPtr &batch_index) {
  auto device_addr = std::dynamic_pointer_cast<device::DeviceAddress>(device->device_address());
  MS_EXCEPTION_IF_NULL(device_addr);
  uint8_t *device_ptr = reinterpret_cast<uint8_t *>(const_cast<void *>(device_addr->GetPtr()));
  MS_EXCEPTION_IF_NULL(device_ptr);
  auto in_shape = device->shape();
  if (in_shape.size() != 4) {
    MS_LOG_EXCEPTION << "The shape size of Cache input mapping tensor should be 4, but got: " << in_shape.size();
  }

  auto type_byte = GetTypeByte(TypeIdToType(device->data_type()));

  auto begin_data = reinterpret_cast<int64_t *>(begin->data_c())[0];
  auto end_data = reinterpret_cast<int64_t *>(end->data_c())[0];
  auto dst_index_data = reinterpret_cast<int64_t *>(dst_index->data_c())[0];
  auto batch_index_data = reinterpret_cast<int64_t *>(batch_index->data_c())[0];

  auto shape_1 = batch_index_data * in_shape[1] * in_shape[2] * in_shape[3];
  auto shape_2 = in_shape[2] * in_shape[3];
  for (int64_t i = 0; i < in_shape[1]; i++) {
    for (int64_t j = begin_data; j < end_data; j++) {
      size_t src_offset = LongToSize((shape_1 + i * shape_2 + j * in_shape[3]) * type_byte);
      size_t dst_offset =
        LongToSize((shape_1 + i * shape_2 + (j - begin_data + dst_index_data) * in_shape[3]) * type_byte);
      size_t block_size = LongToSize(in_shape[3] * type_byte);
      device_addr->AsyncCopyDeviceToDevice(device_ptr + dst_offset, device_ptr + src_offset, block_size);
    }
  }
}
}  // namespace inference
}  // namespace mindspore
