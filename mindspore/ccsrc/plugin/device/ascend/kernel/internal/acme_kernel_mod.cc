/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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

#include "plugin/device/ascend/kernel/internal/acme_kernel_mod.h"

#include <functional>
#include <utility>
#include "plugin/device/ascend/kernel/internal/acme/acme_helper.h"
#include "plugin/device/ascend/kernel/internal/internal_kernel_in_out_map.h"
#include "transform/acl_ir/op_api_cache.h"
#include <chrono>

namespace mindspore {
namespace kernel {
bool AcmeKernelMod::Init(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  acme_to_ms_input_indices_mapper_.clear();
  acme_to_ms_output_indices_mapper_.clear();

  bool input_mutable = false;
  auto in_idx_list = InternalKernelModInOutMap::GetInstance()->GetKernelInMap(kernel_name_, &input_mutable);
  if (input_mutable) {
    for (size_t i = 0; i < inputs.size(); i++) {
      (void)acme_to_ms_input_indices_mapper_.emplace_back(i);
    }
  } else {
    for (size_t i = 0; i < in_idx_list.size(); i++) {
      (void)acme_to_ms_input_indices_mapper_.emplace_back(static_cast<size_t>(in_idx_list.at(i)));
    }
  }

  bool output_mutable = false;
  auto out_idx_list = InternalKernelModInOutMap::GetInstance()->GetKernelOutMap(kernel_name_, &output_mutable);
  if (output_mutable) {
    for (size_t i = 0; i < outputs.size(); i++) {
      (void)acme_to_ms_output_indices_mapper_.emplace_back(i);
    }
  } else {
    for (size_t i = 0; i < out_idx_list.size(); i++) {
      (void)acme_to_ms_output_indices_mapper_.emplace_back(out_idx_list.at(i));
    }
  }

  for (size_t i = 0; i < acme_to_ms_input_indices_mapper_.size(); i++) {
    acme_inputs_addr_.emplace_back(nullptr);
    acme_inputs_shape_.emplace_back(acme::ShapeInfo{0});
  }

  for (size_t i = 0; i < acme_to_ms_output_indices_mapper_.size(); i++) {
    acme_outputs_addr_.emplace_back(nullptr);
    acme_outputs_shape_.emplace_back(acme::ShapeInfo{0});
  }

  for (size_t i = 0; i < inputs.size(); i++) {
    for (auto idx : in_idx_list) {
      if (i == static_cast<size_t>(idx)) {
        continue;
      }

      recreate_cared_indices_.emplace_back(idx);
    }
  }

  // find NZ format output to do extra resize
  for (size_t i = 0; i < outputs.size(); i++) {
    if (outputs[i]->GetStringFormat() == kOpFormat_FRAC_NZ) {
      nz_output_indices_.emplace_back(i);
    }
  }

  return true;
}

bool AcmeKernelMod::IsNeedRecreate(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  if (acme_op_ == nullptr) {
    MS_LOG(ERROR) << "acme_op_ == nullptr";
    return true;
  }
  transform::g_hash_offset = 0;
  for (auto idx : recreate_cared_indices_) {
    auto input = inputs[idx];
    auto type = input->type_id();
    if (type == kObjectTypeNumber) {
      auto data_type = input->dtype_id();
      MS_LOG(ERROR) << "data_type: " << data_type;
      switch (data_type) {
        case kNumberTypeBool: {
          auto value = input->GetValueWithCheck<bool>();
          transform::GatherHash(value);
          MS_LOG(ERROR) << "bool";
          break;
        }
        case kNumberTypeInt32: {
          auto value = input->GetValueWithCheck<int32_t>();
          transform::GatherHash(value);
          MS_LOG(ERROR) << "int32_t";
          break;
        }
        case kNumberTypeInt64: {
          auto value = input->GetValueWithCheck<int64_t>();
          transform::GatherHash(value);
          MS_LOG(ERROR) << "int64_t";
          break;
        }
        case kNumberTypeFloat32: {
          auto value = input->GetValueWithCheck<float>();
          transform::GatherHash(value);
          MS_LOG(ERROR) << "float";
          break;
        }
        case kNumberTypeFloat64: {
          auto value = input->GetValueWithCheck<double>();
          transform::GatherHash(value);
          MS_LOG(ERROR) << "double";
          break;
        }
        default:
          MS_LOG(INTERNAL_EXCEPTION) << "Unsupported dtype " << data_type << ", kenrel_name: " << kernel_name_
                                     << ", index: " << idx;
      }
    } else if (type == kObjectTypeTuple || type == kObjectTypeList) {
      auto data_type = input->dtype_id();
      MS_LOG(ERROR) << "data_type: " << data_type;
      switch (data_type) {
        case kNumberTypeInt32: {
          auto value = input->GetValueWithCheck<std::vector<int32_t>>();
          transform::GatherHash(value);
          MS_LOG(ERROR) << "int32_t";
          break;
        }
        case kNumberTypeInt64: {
          auto value = input->GetValueWithCheck<std::vector<int64_t>>();
          transform::GatherHash(value);
          MS_LOG(ERROR) << "int64_t";
          break;
        }
        default:
          MS_LOG(INTERNAL_EXCEPTION) << "Unsupported dtype " << data_type << ", kenrel_name: " << kernel_name_
                                     << ", index: " << idx;
      }
    } else if (type == kMetaTypeNone) {
      transform::GatherHash(type);
      MS_LOG(ERROR) << "kMetaTypeNone";
    } else if (type != kObjectTypeTensorType) {
      MS_LOG(INTERNAL_EXCEPTION) << "Unsupported type: " << type << ", kenrel_name: " << kernel_name_
                                 << ", index: " << idx;
    }
  }

  if (transform::g_hash_offset == 0) {
    return false;
  }

  auto hash_id = transform::calc_hash_id();
  if (hash_id != last_key_) {
    last_key_ = hash_id;
    MS_LOG(ERROR) << "hash_id != last_key_: " << last_key_ << " " << hash_id;
    return true;
  }
  return false;
}

uint64_t AcmeKernelMod::GenerateTilingKey(const std::vector<KernelTensor *> &inputs) {
  return AcmeTilingCache::GenerateKey(kernel_name_, inputs);
}

void AcmeKernelMod::GetOrGenerateTiling(const std::vector<KernelTensor *> &inputs,
                                        const std::vector<KernelTensor *> &outputs) {
  auto key = GenerateTilingKey(inputs);
  std::lock_guard<SimpleSpinLock> lock(lock_);
  auto tiling_cache_item = AcmeTilingCache::GetInstance().Bind(key);
  AcmeTilingCache::GetInstance().Unbind(last_item_);
  if (tiling_cache_item == nullptr) {
    auto tiling_size = acme_op_->GetTilingSize();
    auto host_addr = TilingMemMgr::GetInstance().pool_host_.Malloc(tiling_size);
    acme::HostRunInfoPtr host_run_info_ptr = nullptr;
    auto status = acme_op_->Tiling(host_addr, &host_run_info_ptr);
    if (status != acme::kAcmeOk || host_run_info_ptr == nullptr) {
      MS_LOG(EXCEPTION) << "Tiling error for " << kernel_name_ << ", status: " << status
                        << ", host_run_info_ptr: " << host_run_info_ptr;
    }

    auto device_addr = TilingMemMgr::GetInstance().pool_device_.Malloc(tiling_size);
    TilingMemMgr::GetInstance().CopyAsync(host_addr, device_addr, tiling_size);
    auto tiling_info = std::make_shared<acme::TilingInfo>(device_addr, nullptr);
    acme_op_->SetTilingInfo(tiling_info);
    tiling_info->host_run_info_ = host_run_info_ptr;
    workspace_size_list_ = acme_op_->GetWorkspaceSize();
    tiling_info->host_run_info_->SetWorkSpaceSize(workspace_size_list_);
    auto tiling_info_ptr = std::make_shared<TilingCacheItem>(tiling_info, host_addr, tiling_size);
    if (TilingMemMgr::GetInstance().pool_device_.IsOutOfPoolMem(device_addr)) {
      // tiling mem pool is full, comb out some items which are not recently used with high probability
      auto erased_items = AcmeTilingCache::GetInstance().CombOutSuspectedUselessItems();
      if (!erased_items.empty()) {
        for (auto &item : erased_items) {
          TilingMemMgr::GetInstance().pool_device_.Free(item->tiling_info_->tiling_addr_, item->size_);
          TilingMemMgr::GetInstance().pool_host_.Free(item->host_addr_, item->size_);
        }
        TilingMemMgr::GetInstance().pool_device_.Rearrange();
        TilingMemMgr::GetInstance().pool_host_.Rearrange();
      }
      MS_LOG(INFO) << "The tiling memory pool is full, comb out not used items: " << erased_items.size();
    }
    (void)AcmeTilingCache::GetInstance().Insert(key, tiling_info_ptr);
    last_item_ = tiling_info_ptr;
  } else {
    acme_op_->SetTilingInfo(tiling_cache_item->tiling_info_);
    workspace_size_list_ = tiling_cache_item->tiling_info_->host_run_info_->GetWorkSpaceSize();
    last_item_ = tiling_cache_item;
  }
  acme_wss_addr_.resize(workspace_size_list_.size());
}

void AcmeKernelMod::GetAcmeKernel(const std::vector<KernelTensor *> &inputs,
                                  const std::vector<KernelTensor *> &outputs) {
  auto end1 = std::chrono::steady_clock::now();
  if (IsNeedRecreate(inputs, outputs)) {
    MS_LOG(ERROR) << "IsNeedRecreate is true " << kernel_name_;
    auto end2 = std::chrono::steady_clock::now();
    acme::InputsImmutableInfoList inputs_ii;
    acme::OutputsImmutableInfoList outputs_ii;
    for (size_t i = 0; i < acme_to_ms_input_indices_mapper_.size(); i++) {
      auto ms_index = acme_to_ms_input_indices_mapper_[i];
      auto dtype = TransAcmeDataType(inputs[ms_index]->dtype_id());
      auto format = TransAcmeFormat(inputs[ms_index]->format());
      inputs_ii.emplace_back(dtype, format);
    }

    for (size_t i = 0; i < acme_to_ms_output_indices_mapper_.size(); i++) {
      auto ms_index = acme_to_ms_output_indices_mapper_[i];
      auto dtype = TransAcmeDataType(outputs[ms_index]->dtype_id());
      auto format = TransAcmeFormat(outputs[ms_index]->format());
      outputs_ii.emplace_back(dtype, format);
    }

    auto end3 = std::chrono::steady_clock::now();
    acme_op_ = CreateKernel(inputs_ii, outputs_ii, inputs, outputs);
    auto end4 = std::chrono::steady_clock::now();
    MS_EXCEPTION_IF_NULL(acme_op_);
    auto status = acme_op_->Init();
    if (status != acme::kAcmeOk) {
      acme_op_ = nullptr;
      MS_LOG(ERROR) << "Init AcmeKernel failed, kenrel_name: " << kernel_name_;
    }
    auto end5 = std::chrono::steady_clock::now();

    auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - end1);
    auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(end3 - end2);
    auto duration3 = std::chrono::duration_cast<std::chrono::microseconds>(end4 - end3);
    auto duration4 = std::chrono::duration_cast<std::chrono::microseconds>(end5 - end4);
    MS_LOG(ERROR) << "2_1. IsNeedRecreate: " << duration1.count();
    MS_LOG(ERROR) << "2_2. TransAcmeDataType: " << duration2.count();
    MS_LOG(ERROR) << "2_3. CreateKernel: " << duration3.count();
    MS_LOG(ERROR) << "2_4. Init: " << duration4.count();
  }
}

int AcmeKernelMod::Resize(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs) {
  MS_LOG(ERROR) << "Resize start=======================================================";
  auto ret = KernelMod::Resize(inputs, outputs);
  if (ret != KRET_OK) {
    MS_LOG(ERROR) << "Kernel " << kernel_name_ << " Resize failed";
    return ret;
  }
  static int64_t count_resize = 0;
  auto end1 = std::chrono::steady_clock::now();
  // update NZ format output output_size
  for (size_t i = 0; i < nz_output_indices_.size(); ++i) {
    auto index = nz_output_indices_[i];
    auto &output = outputs[index];
    MS_EXCEPTION_IF_NULL(output);
    auto shape = output->GetShapeVector();
    auto dev_shape = trans::TransShapeToDevice(shape, kOpFormat_FRAC_NZ, output->dtype_id());
    auto type_size = GetTypeByte(TypeIdToType(output->dtype_id()));
    auto tensor_size = dev_shape.empty()
                         ? std::accumulate(shape.begin(), shape.end(), type_size, std::multiplies<size_t>())
                         : std::accumulate(dev_shape.begin(), dev_shape.end(), type_size, std::multiplies<size_t>());
    output_size_list_[index] = tensor_size;
  }
  auto end2 = std::chrono::steady_clock::now();

  GetAcmeKernel(inputs, outputs);
  MS_LOG(ERROR) << "Resize acme_op_: " << &acme_op_;
  MS_LOG(ERROR) << "Resize this: " << this;
  if (acme_op_ == nullptr) {
    return KRET_RESIZE_FAILED;
  }
  auto end3 = std::chrono::steady_clock::now();

  for (size_t i = 0; i < acme_to_ms_input_indices_mapper_.size(); i++) {
    auto ms_index = acme_to_ms_input_indices_mapper_[i];
    auto shape = TransAcmeShape(inputs[ms_index]->GetShapeVector());
    if (inputs[ms_index]->dtype_id() == kMetaTypeNone) {
      shape = {};
    }
    acme_inputs_shape_[i] = std::move(shape);
  }

  for (size_t i = 0; i < acme_to_ms_output_indices_mapper_.size(); i++) {
    auto ms_index = acme_to_ms_output_indices_mapper_[i];
    auto shape = TransAcmeShape(outputs[ms_index]->GetShapeVector());
    if (outputs[ms_index]->dtype_id() == kMetaTypeNone) {
      shape = {};
    }
    acme_outputs_shape_[i] = std::move(shape);
  }
  auto end4 = std::chrono::steady_clock::now();

  auto acme_ret = acme_op_->UpdateShape(acme_inputs_shape_, acme_outputs_shape_);
  if (acme_ret != acme::kAcmeOk) {
    MS_LOG(ERROR) << "AcmeKernel UpdateShape failed, kernel_name: " << kernel_name_;
    return KRET_RESIZE_FAILED;
  }
  auto end5 = std::chrono::steady_clock::now();

  GetOrGenerateTiling(inputs, outputs);
  auto end6 = std::chrono::steady_clock::now();

  auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(end2 - end1);
  auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(end3 - end2);
  auto duration3 = std::chrono::duration_cast<std::chrono::microseconds>(end4 - end3);
  auto duration4 = std::chrono::duration_cast<std::chrono::microseconds>(end5 - end4);
  auto duration5 = std::chrono::duration_cast<std::chrono::microseconds>(end6 - end5);
  auto duration6 = std::chrono::duration_cast<std::chrono::microseconds>(end6 - end1);

  MS_LOG(ERROR) << "count_resize: " << count_resize;
  MS_LOG(ERROR) << "1. nz ouput: " << duration1.count();
  MS_LOG(ERROR) << "2. GetAcmeKernel: " << duration2.count();
  MS_LOG(ERROR) << "3. TransAcmeShape: " << duration3.count();
  MS_LOG(ERROR) << "4. UpdateShape: " << duration4.count();
  MS_LOG(ERROR) << "5. GetOrGenerateTiling: " << duration5.count();
  MS_LOG(ERROR) << "6. total: " << duration6.count();
  ++count_resize;
  MS_LOG(ERROR) << "Resize end=======================================================";
  return KRET_OK;
}

void AcmeKernelMod::UpdateAddr(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &outputs,
                               const std::vector<KernelTensor *> &workspace) {
  for (size_t i = 0; i < acme_to_ms_input_indices_mapper_.size(); i++) {
    auto ms_index = acme_to_ms_input_indices_mapper_[i];
    acme_inputs_addr_[i] = inputs[ms_index]->device_ptr();
  }

  for (size_t i = 0; i < acme_to_ms_output_indices_mapper_.size(); i++) {
    auto ms_index = acme_to_ms_output_indices_mapper_[i];
    acme_outputs_addr_[i] = outputs[ms_index]->device_ptr();
  }

  for (size_t i = 0; i < workspace.size(); i++) {
    acme_wss_addr_[i] = workspace[i]->device_ptr();
  }
}

bool AcmeKernelMod::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                           const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  UpdateAddr(inputs, outputs, workspace);
  acme::AcmeStatus status =
    acme_op_->Launch(acme_inputs_addr_, acme_outputs_addr_, acme_wss_addr_, stream_ptr, fullname_);
  return (status == acme::AcmeStatus::kAcmeOk);
}
}  // namespace kernel
}  // namespace mindspore
