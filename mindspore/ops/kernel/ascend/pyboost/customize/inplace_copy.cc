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

#include "kernel/ascend/pyboost/customize/inplace_copy.h"
#include <algorithm>
#include <memory>
#include <string>
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "mindspore/ccsrc/pyboost/op_register.h"
#include "mindspore/ccsrc/pyboost/pyboost_utils.h"
#include "kernel/ascend/pyboost/aclnn_utils.h"
#include "mindspore/ccsrc/pyboost/auto_generate/inplace_copy.h"
#include "plugin/res_manager/ascend/ascend_device_address/ascend_device_address.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
device::DeviceType GetTensorDeviceType(const std::shared_ptr<OpRunner> &op, const TensorPtr &tensor,
                                       const std::string &name) {
  auto device_type = device::DeviceType::kCPU;
  auto addr = tensor->device_address();
  if (addr != nullptr) {
    auto device_address = std::static_pointer_cast<device::DeviceAddress>(addr);
    device_type = device_address->GetDeviceType();
  } else {
    MS_LOG(DEBUG) << "For InplaceCopy, " << name << " don't have device_address, set it to host tensor.";
  }
  if (MS_UNLIKELY(device_type != device::DeviceType::kAscend && device_type != device::DeviceType::kCPU)) {
    MS_LOG(EXCEPTION) << "For InplaceCopy, device_type must be Ascend or CPU, but got "
                      << GetDeviceNameByType(device_type);
  }
  return device_type;
}

tensor::TensorPtr FastEmptyLike(const TensorPtr &input) {
  std::string device_name;
  auto device_address = std::static_pointer_cast<device::DeviceAddress>(input->device_address());
  if (device_address != nullptr) {
    device_name = device_address->device_name();
    MS_LOG(DEBUG) << "Using input tensor device_name: " << device_name;
  } else {
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    MS_LOG(DEBUG) << "Using default device_name: " << device_name;
  }

  auto device_ctx = runtime::OpRunner::GetDeviceContext(device_name);
  MS_EXCEPTION_IF_NULL(device_ctx);
  std::vector<tensor::TensorPtr> outputs;
  kernel::pyboost::PyBoostUtils::CreateOutputTensor(input->data_type(), input->shape(), &outputs);
  kernel::pyboost::PyBoostUtils::PrepareOpOutputs(device_ctx, 0, outputs);
  auto fn = [device_ctx, outputs]() { kernel::pyboost::PyBoostUtils::MallocOpOutputs(device_ctx, outputs); };

  if (!runtime::OpExecutor::NeedSync()) {
    runtime::OpExecutor::GetInstance().PushSimpleOpRunTask(
      std::make_shared<runtime::PassthroughNoWaitDeviceTask>(fn));
  } else {
    fn();
  }

  return outputs.at(kIndex0);
}
}  // namespace

tensor::TensorPtr InplaceCopyD2D(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src) {
  MS_LOG(DEBUG) << "Call InplaceCopy D2D start";
  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), dst, src);
  op->set_outputs({dst});
  // Async
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([op, dst, src]() {
    auto device_context = op->device_context();
    // Malloc for input tensors
    PyBoostUtils::MallocOpInputs(device_context, dst, src);

    // Inplace output need be front
    LAUNCH_ACLNN(aclnnInplaceCopy, device_context, op->stream_id(), dst, src);
    MS_LOG(DEBUG) << "Launch InplaceCopy D2D end";
  }));
  return op->output(0);
}

tensor::TensorPtr InplaceCopyH2D(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                                 const bool &non_blocking) {
  // make sure op execute end before data copy
  runtime::Pipeline::Get().WaitForward();
  auto dst_device_type = GetTensorDeviceType(op, dst, "dst");
  auto src_device_type = GetTensorDeviceType(op, src, "src");
  if (dst_device_type != device::DeviceType::kAscend || src_device_type != device::DeviceType::kCPU) {
    MS_LOG(EXCEPTION) << "For InplaceCopyH2D, dst must be device tensor and src must be host tensor. But got dst on "
                      << GetDeviceNameByType(dst_device_type) << " and src on " << GetDeviceNameByType(src_device_type);
  }

  auto src_is_contiguous = src->is_contiguous();
  auto src_storage_offset = LongToSize(src->storage_offset());

  if (dst->shape() != src->shape() || dst->Dtype()->type_id() != src->Dtype()->type_id() || !src_is_contiguous ||
      src_storage_offset != 0) {
    MS_LOG(DEBUG) << "InplaceCopyH2D don't support BroadCast, DtypeCast and discontiguous/view src yet.";
    return InplaceCopyD2D(op, dst, src);
  }

  auto dst_is_contiguous = dst->is_contiguous();
  auto dst_contig = dst_is_contiguous ? dst : FastEmptyLike(dst);
  auto dst_storage_offset = LongToSize(dst_contig->storage_offset());
  size_t dst_item_size = dst_contig->Size() / dst_contig->DataSize();
  size_t dst_data_offset = dst_storage_offset * dst_item_size;

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), dst_contig);
  PyBoostUtils::MallocOpInputs(op->device_context(), dst_contig);

  auto dst_addr = dst_contig->device_address();
  auto dst_device_address = std::static_pointer_cast<device::DeviceAddress>(dst_addr);
  MS_EXCEPTION_IF_NULL(dst_device_address);

  void *dst_ptr = static_cast<void *>(static_cast<uint8_t *>(dst_device_address->GetMutablePtr()) + dst_data_offset);

  if (!non_blocking) {
    auto sync_ok = op->device_context()->device_res_manager_->SyncStream(op->stream_id());
    if (!sync_ok) {
      MS_LOG(EXCEPTION) << "For InplaceCopyH2D, SyncStream failed with non_blocking = " << non_blocking;
    }
    auto ret_rt_memcpy = CALL_ASCEND_API(aclrtMemcpy, dst_ptr, dst_contig->Size(), src->data_ptr()->data(), src->Size(),
                                         ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "For InplaceCopyH2D, aclrtMemcpy call failed with error = " << ret_rt_memcpy;
    }
  } else {
    auto stream_ptr = op->device_context()->device_res_manager_->GetStream(op->stream_id());
    auto ret_rt_memcpy = CALL_ASCEND_API(aclrtMemcpyAsync, dst_ptr, dst_contig->Size(), src->data_ptr()->data(),
                                         src->Size(), ACL_MEMCPY_HOST_TO_DEVICE, stream_ptr);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "For InplaceCopyH2D, aclrtMemcpyAsync call failed with error = " << ret_rt_memcpy;
    }
  }

  if (!dst_is_contiguous) {
    InplaceCopyD2D(op, dst, dst_contig);
  }

  dst->set_sync_status(kNeedSyncDeviceToHost);
  op->set_outputs({dst});
  return op->output(0);
}

tensor::TensorPtr InplaceCopyD2H(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src,
                                 const bool &non_blocking) {
  // make sure op execute end before data copy
  runtime::Pipeline::Get().WaitForward();
  auto dst_device_type = GetTensorDeviceType(op, dst, "dst");
  auto src_device_type = GetTensorDeviceType(op, src, "src");
  if (dst_device_type != device::DeviceType::kCPU || src_device_type != device::DeviceType::kAscend) {
    MS_LOG(EXCEPTION) << "For InplaceCopyD2H, dst must be host tensor and src must be device tensor. But got dst on "
                      << GetDeviceNameByType(dst_device_type) << " and src on " << GetDeviceNameByType(src_device_type);
  }

  auto dst_is_contiguous = dst->is_contiguous();
  auto dst_storage_offset = LongToSize(dst->storage_offset());

  if (dst->shape() != src->shape() || dst->Dtype()->type_id() != src->Dtype()->type_id() || !dst_is_contiguous ||
      dst_storage_offset != 0) {
    MS_LOG(DEBUG) << "InplaceCopyD2H don't support BroadCast, DtypeCast and discontiguous/view dst yet.";
    return InplaceCopyD2D(op, dst, src);
  }

  auto dst_addr = dst->device_address();
  if (dst_addr != nullptr) {
    dst->data_sync();
    dst->set_device_address(nullptr);
  }
  auto src_storage_offset = LongToSize(src->storage_offset());
  size_t src_item_size = src->Size() / src->DataSize();
  size_t src_data_offset = src_storage_offset * src_item_size;

  PyBoostUtils::PrepareOpInputs(op->device_context(), op->stream_id(), src);
  PyBoostUtils::MallocOpInputs(op->device_context(), src);

  auto src_addr = src->device_address();
  auto src_device_address = std::static_pointer_cast<device::DeviceAddress>(src_addr);
  MS_EXCEPTION_IF_NULL(src_device_address);

  void *src_ptr = static_cast<void *>(static_cast<uint8_t *>(src_device_address->GetMutablePtr()) + src_data_offset);

  if (!non_blocking) {
    auto sync_ok = op->device_context()->device_res_manager_->SyncStream(op->stream_id());
    if (!sync_ok) {
      MS_LOG(EXCEPTION) << "For InplaceCopyD2H, SyncStream failed with non_blocking = " << non_blocking;
    }
    auto ret_rt_memcpy = CALL_ASCEND_API(aclrtMemcpy, dst->data_ptr()->data(), dst->Size(), src_ptr, src->Size(),
                                         ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "For InplaceCopyD2H, aclrtMemcpy call failed with error = " << ret_rt_memcpy;
    }
  } else {
    auto stream_ptr = op->device_context()->device_res_manager_->GetStream(op->stream_id());
    auto ret_rt_memcpy = CALL_ASCEND_API(aclrtMemcpyAsync, dst->data_ptr()->data(), dst->Size(), src_ptr, src->Size(),
                                         ACL_MEMCPY_DEVICE_TO_HOST, stream_ptr);
    if (ret_rt_memcpy != ACL_ERROR_NONE) {
      MS_LOG(EXCEPTION) << "For InplaceCopyD2H, aclrtMemcpyAsync call failed with error = " << ret_rt_memcpy;
    }
  }

  dst->set_sync_status(kNeedSyncHostToDevice);
  op->set_outputs({dst});
  return op->output(0);
}

tensor::TensorPtr InplaceCopyH2H(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst, const TensorPtr &src) {
  if (dst->shape() == src->shape() && dst->Dtype()->type_id() == src->Dtype()->type_id()) {
    constexpr size_t kGrainSize = 32768;
    auto copy_size = std::max(dst->DataSize(), src->DataSize());
    if (copy_size < kGrainSize) {
      auto dst_addr = dst->device_address();
      if (dst_addr != nullptr) {
        dst->data_sync();
        dst->set_device_address(nullptr);
      }
      auto src_addr = src->device_address();
      if (src_addr != nullptr) {
        src->data_sync();
        src->set_device_address(nullptr);
      }
      auto size = dst->Size();
      auto ret = memcpy_s(dst->data_c(), size, src->data_c(), size);
      if (ret != EOK) {
        MS_LOG(EXCEPTION) << "InplaceCopyH2H fast copy failed, memcpy_s failed with error: " << ret;
      }
      op->set_outputs({dst});
      return op->output(0);
    }
  }

  auto cpu_copy_op = CREATE_PYBOOST_OP(InplaceCopy, "CPU");
  (void)cpu_copy_op->Call(dst, src, std::make_shared<BoolImm>(false));
  op->set_outputs(cpu_copy_op->outputs());
  return op->output(0);
}

tensor::TensorPtr InplaceCopyAscendCustomize(const std::shared_ptr<OpRunner> &op, const TensorPtr &dst,
                                             const TensorPtr &src, const BoolImmPtr &non_blocking) {
  auto dst_device_type = GetTensorDeviceType(op, dst, "dst");
  auto src_device_type = GetTensorDeviceType(op, src, "src");
  MS_LOG(DEBUG) << "InplaceCopy Launch with dst tensor on " << GetDeviceNameByType(dst_device_type)
                << "and src tensor on" << GetDeviceNameByType(src_device_type);
  if (dst_device_type == device::DeviceType::kAscend) {
    if (src_device_type == device::DeviceType::kAscend) {
      return InplaceCopyD2D(op, dst, src);
    } else {
      return InplaceCopyH2D(op, dst, src, non_blocking->value());
    }
  } else if (dst_device_type == device::DeviceType::kCPU) {
    if (src_device_type == device::DeviceType::kAscend) {
      return InplaceCopyD2H(op, dst, src, non_blocking->value());
    } else {
      return InplaceCopyH2H(op, dst, src);
    }
  }

  return InplaceCopyD2D(op, dst, src);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
