/**
 * Copyright 2020-2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/hccl/hcom_send.h"

#include <string>
#include <utility>

#include "plugin/device/ascend/hal/hccl_adapter/hccl_adapter.h"
#include "include/common/utils/parallel_context.h"
#include "runtime/graph_scheduler/actor/memory_manager_actor.h"
#include "include/backend/distributed/collective/collective_manager.h"
#include "transform/symbol/symbol_utils.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"

namespace mindspore {
namespace kernel {
constexpr int64_t DYNAMIC_SHAPE = -1;
bool HcomSendKernel::SendDynamicShapeByDevice() {
  std::vector<int64_t> real_shape = hccl_kernel_output_shape_list_[0];
  // We reserve 512 bytes for the shape.
  if (real_shape.size() * sizeof(size_t) > kP2PDynamicShapeBuffSize) {
    MS_LOG(EXCEPTION) << "The shape of HCCL send is " << real_shape
                      << ", total size is greater than reserved 512 bytes.";
  }

  // Add shape rank to shape vector so that the peer could deserialize the shape value.
  real_shape.insert(real_shape.begin(), real_shape.size());
  auto ret = aclrtMemcpyAsync(data_shape_device_ptr_, real_shape.size() * sizeof(size_t), real_shape.data(),
                              real_shape.size() * sizeof(size_t), ACL_MEMCPY_HOST_TO_DEVICE, ds_stream_);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Copy dynamic shape for HcclSend failed. ret:" << ret;
  }

  auto hccl_result =
    hccl::HcclAdapter::GetInstance().HcclSend(data_shape_device_ptr_, kP2PDynamicShapeBuffSize / sizeof(size_t),
                                              HCCL_DATA_TYPE_INT64, dest_rank_, ds_stream_, ds_comm_);
  if (hccl_result != HCCL_SUCCESS) {
    MS_LOG(EXCEPTION) << "HcomSend dynamic shape failed, ret:" << hccl_result;
  }
  if (!device::ascend::AscendStreamMng::GetInstance().SyncStream(ds_stream_)) {
    MS_LOG(EXCEPTION) << "Sync stream error for dynamic shape Send to dst rank:" << dest_rank_;
  }
  return true;
}

int HcomSendKernel::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  if (!CalcTypeShapeAndCount(inputs, outputs)) {
    return KRET_RESIZE_FAILED;
  }

  // update output_size_list_
  output_size_list_.clear();

  for (ulong i = 0; i < loop_size_; ++i) {
    size_t size = 0;
    if (!HcomUtil::GetHcclOpSize(GetHcclDataType(), hccl_kernel_output_shape_list_[i], &size)) {
      MS_LOG(INTERNAL_EXCEPTION) << "GetHcclOpOutputSize failed";
    }
    output_size_list_.push_back(size);
  }

  // if dynamic shape, send the shape
  if (!get_shape_attr_flag_) {
    MS_EXCEPTION_IF_NULL(primitive_);
    auto value = primitive_->GetAttr("shape");
    MS_EXCEPTION_IF_NULL(value);

    if (!value->isa<ValueSequence>()) {
      MS_LOG(INTERNAL_EXCEPTION) << "The shape is not value sequence: " << value->ToString();
    }

    std::vector<ValuePtr> vals = value->cast<ValueSequencePtr>()->value();
    if (vals.empty()) {
      return KRET_OK;
    }

    if (vals[0]->isa<Int32Imm>()) {
      auto shape_v = GetValue<std::vector<int32_t>>(value);
      is_dynamic_shape_ = (std::count(shape_v.cbegin(), shape_v.cend(), DYNAMIC_SHAPE) > 0);
    } else if (vals[0]->isa<Int64Imm>()) {
      auto shape_v = GetValue<std::vector<int64_t>>(value);
      is_dynamic_shape_ = (std::count(shape_v.cbegin(), shape_v.cend(), DYNAMIC_SHAPE) > 0);
    } else {
      MS_LOG(INTERNAL_EXCEPTION) << "The value of shape is not int32 or int64: " << value->ToString();
    }
    if (is_dynamic_shape_) {
      PrepareDeviceResForDynamicP2P();
    }
    get_shape_attr_flag_ = true;
  }
  if (is_dynamic_shape_ && !SendDynamicShapeByDevice()) {
    MS_LOG(EXCEPTION) << "Failed to HcclSend dynamic shape.";
  }

  return KRET_OK;
}

bool HcomSendKernel::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &,
                            const std::vector<KernelTensor *> &, void *stream_ptr) {
  MS_LOG(DEBUG) << "HcomSend launch";
  if (inputs.empty() || hccl_data_type_list_.empty()) {
    MS_LOG(ERROR) << "Invalid HcomSend input size or data type size (" << inputs.size() << ", "
                  << hccl_data_type_list_.size() << ").";
    return false;
  }

  MS_EXCEPTION_IF_NULL(inputs[0]);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto hccl_result = hccl::HcclAdapter::GetInstance().HcclSend(inputs[0]->device_ptr(), hccl_count_,
                                                               hccl_data_type_list_[0], dest_rank_, stream_ptr, comm_);
  if (hccl_result != HCCL_SUCCESS) {
    MS_LOG(ERROR) << "HcomSend failed, ret:" << hccl_result;
    return false;
  }
  return true;
}
}  // namespace kernel
}  // namespace mindspore
