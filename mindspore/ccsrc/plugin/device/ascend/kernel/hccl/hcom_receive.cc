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

#include "plugin/device/ascend/kernel/hccl/hcom_receive.h"

#include <mutex>
#include <string>
#include <functional>
#include "include/common/utils/parallel_context.h"
#include "proto/topology.pb.h"
#include "kernel/framework_utils.h"
#include "include/backend/optimizer/helper.h"
#include "include/backend/distributed/collective/collective_manager.h"
#include "mindspore/core/include/utils/ms_utils.h"
#include "runtime/graph_scheduler/actor/memory_manager_actor.h"
#include "plugin/device/ascend/hal/device/ascend_stream_manager.h"
#include "plugin/device/ascend/hal/hccl_adapter/hccl_adapter.h"

namespace mindspore {
namespace kernel {
bool HcomReceiveKernel::ReceiveDynamicShapeByDevice() {
  auto hccl_result =
    hccl::HcclAdapter::GetInstance().HcclRecv(data_shape_device_ptr_, kP2PDynamicShapeBuffSize / sizeof(size_t),
                                              HCCL_DATA_TYPE_INT64, src_rank_, ds_stream_, ds_comm_);
  if (hccl_result != HCCL_SUCCESS) {
    MS_LOG(EXCEPTION) << "HcomReceive failed, ret:" << hccl_result;
  }

  // Get the first element of received data as shape rank so that we could resize recv_shape_.
  size_t shape_rank;
  auto ret1 = aclrtMemcpyAsync(&shape_rank, sizeof(size_t), data_shape_device_ptr_, sizeof(size_t),
                               ACL_MEMCPY_DEVICE_TO_HOST, ds_stream_);
  if (ret1 != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Copy dynamic shape rank for HcclRecv failed. ret:" << ret1;
  }
  // Must sync stream before get shape data.
  if (!device::ascend::AscendStreamMng::GetInstance().SyncStream(ds_stream_)) {
    MS_LOG(EXCEPTION) << "Sync stream error for dynamic shape Send to dst rank:" << dest_rank_;
  }
  recv_shape_.resize(shape_rank);

  // Get real shape data from the buffer.
  auto ret2 = aclrtMemcpyAsync(recv_shape_.data(), shape_rank * sizeof(size_t),
                               reinterpret_cast<char *>(data_shape_device_ptr_) + sizeof(size_t),
                               shape_rank * sizeof(size_t), ACL_MEMCPY_DEVICE_TO_HOST, ds_stream_);
  if (ret2 != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "Copy dynamic shape rank for HcclRecv failed. ret:" << ret2;
  }
  if (!device::ascend::AscendStreamMng::GetInstance().SyncStream(ds_stream_)) {
    MS_LOG(EXCEPTION) << "Sync stream error for dynamic shape Send to dst rank:" << dest_rank_;
  }
  real_shape_ = recv_shape_;
  return true;
}

int HcomReceiveKernel::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  if (!CalcTypeShapeAndCount(inputs, outputs)) {
    return KRET_RESIZE_FAILED;
  }

  // update output_size_list_
  output_size_list_.clear();

  if (!get_shape_attr_flag_) {
    auto shape_v = GetValue<std::vector<int64_t>>(primitive_->GetAttr("shape"));
    is_dynamic_shape_ = (std::count(shape_v.cbegin(), shape_v.cend(), -1) > 0);
    if (is_dynamic_shape_) {
      PrepareDeviceResForDynamicP2P();
    }
    get_shape_attr_flag_ = true;
  }

  if (!is_dynamic_shape_) {
    for (size_t i = 0; i < loop_size_; ++i) {
      size_t size = 0;
      if (!HcomUtil::GetHcclOpSize(GetHcclDataType(), hccl_kernel_output_shape_list_[i], &size)) {
        MS_LOG(INTERNAL_EXCEPTION) << "GetHcclOpOutputSize failed";
      }
      output_size_list_.push_back(size);
    }

    return KRET_OK;
  }
  static auto simu = common::IsCompileSimulation();
  if (simu) {
    MS_LOG(EXCEPTION) << "For " << kernel_name_
                      << ", the output shape depends on the actual execution, and it will affect the accuracy of "
                         "memory in dryrun mode.";
  }

  real_shape_.clear();
  ReceiveDynamicShapeByDevice();
  // resize
  size_t size = 0;
  if (!HcomUtil::GetHcclOpSize(GetHcclDataType(), real_shape_, &size)) {
    MS_LOG(INTERNAL_EXCEPTION) << "GetHcclOpOutputSize failed";
  }
  output_size_list_.push_back(size);

  // update hccl_count_
  if (!HcomUtil::GetHcomCount(primitive_, hccl_data_type_list_, {real_shape_}, inputs.size(), std::nullopt,
                              &hccl_count_)) {
    MS_LOG(ERROR) << "GetHcomCount fail!";
    return KRET_RESIZE_FAILED;
  }

  return KRET_OK;
}

void HcomReceiveKernel::UpdateOutputShapeAndSize(const std::vector<KernelTensor *> &inputs,
                                                 const std::vector<KernelTensor *> &outputs) {
  if (!is_dynamic_shape_) {
    return;
  }
  outputs[kIndex0]->SetShapeVector(real_shape_);
  size_t all_size = LongToSize(std::accumulate(real_shape_.begin(), real_shape_.end(), 1, std::multiplies<int64_t>()));
  outputs[kIndex0]->set_size(all_size * UnitSizeInBytes(outputs[kIndex0]->dtype_id()));
}

bool HcomReceiveKernel::Launch(const std::vector<KernelTensor *> &, const std::vector<KernelTensor *> &,
                               const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_LOG(DEBUG) << "HcomReceive launch";
  if (outputs.empty() || hccl_data_type_list_.empty()) {
    MS_LOG(ERROR) << "Invalid HcomReceive outputs size or data type size (" << outputs.size() << ", "
                  << hccl_data_type_list_.size() << ").";
    return false;
  }
  MS_EXCEPTION_IF_NULL(outputs[0]);
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto comm_lib = distributed::collective::CollectiveManager::instance()->device_comm_lib();
  return comm_lib->Recv(outputs[0]->device_ptr(), hccl_count_, outputs[0]->dtype_id(), src_rank_, group_, stream_ptr);
}
}  // namespace kernel
}  // namespace mindspore
