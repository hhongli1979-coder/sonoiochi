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
#include "plugin/device/ascend/hal/device/ascend_vmm_adapter.h"
#include <map>
#include <vector>
#include <tuple>
#include "utils/convert_utils_base.h"
#include "transform/symbol/symbol_utils.h"
#include "transform/symbol/acl_rt_symbol.h"

namespace mindspore {
namespace device {
namespace ascend {
size_t AscendVmmAdapter::GetRoundUpAlignSize(size_t input_size) const {
  return (input_size + kVmmAlignSize - 1) & ~(kVmmAlignSize - 1);
}

size_t AscendVmmAdapter::GetRoundDownAlignSize(size_t input_size) const { return input_size & ~(kVmmAlignSize - 1); }

size_t AscendVmmAdapter::GetHandleSize(size_t input_size) {
  if (input_size % kVmmAlignSize != 0) {
    MS_LOG(EXCEPTION) << "Input size must be multiple of 2MB, but got " << input_size;
  }
  return input_size / kVmmAlignSize;
}

void AscendVmmAdapter::UmapAndReleaseHandles(const DeviceMemPtr addr, const std::vector<aclrtDrvMemHandle> &handles) {
  for (size_t i = 0; i < handles.size(); i++) {
    auto ret = CALL_ASCEND_API(aclrtUnmapMem, AddressOffset(addr, i * kVmmAlignSize));
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Unmap memory failed.";
    }
    ret = CALL_ASCEND_API(aclrtFreePhysical, handles[i]);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Free physical memory failed.";
    }
  }
}

DeviceMemPtr AscendVmmAdapter::FindVmmSegment(const DeviceMemPtr addr) {
  auto it = vmm_map_.upper_bound(addr);
  if (it == vmm_map_.begin()) {
    return nullptr;
  } else {
    --it;
    if (AddressOffset(it->first, it->second.size) > addr) {
      return it->first;
    }
  }
  return nullptr;
}

void AscendVmmAdapter::ClearAllMemory() {
  for (auto &kv : vmm_map_) {
    UmapAndReleaseHandles(kv.first, kv.second.handles);
  }
  for (auto &addr : all_reserve_mems_) {
    CALL_ASCEND_API(aclrtReleaseMemAddress, addr);
  }
  all_reserve_mems_.clear();
}

AscendVmmAdapter::~AscendVmmAdapter() { ClearAllMemory(); }

size_t AscendVmmAdapter::MmapDeviceMem(const size_t size, const DeviceMemPtr addr) {
  MS_EXCEPTION_IF_NULL(addr);
  MS_LOG(DEBUG) << "VMM MmapDeviceMem size:" << size << ", addr:" << addr;
  auto context = MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(context);
  auto device_id = context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  // aclrtMallocPhysical
  // aclrtMapMem
  auto handle_size = GetHandleSize(size);
  std::vector<aclrtDrvMemHandle> handles;
  handles.reserve(handle_size);

  for (size_t i = 0; i < handle_size; ++i) {
    aclrtDrvMemHandle handle = nullptr;
    aclrtPhysicalMemProp prop = {};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;
    prop.reserve = 0;
    auto ret = CALL_ASCEND_API(aclrtMallocPhysical, &handle, kVmmAlignSize, &prop, 0);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Malloc physical memory failed.";
      UmapAndReleaseHandles(addr, handles);
      return 0;
    }
    ret = CALL_ASCEND_API(aclrtMapMem, AddressOffset(addr, i * kVmmAlignSize), kVmmAlignSize, 0, handle, 0);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(ERROR) << "Map memory failed.";
      UmapAndReleaseHandles(addr, handles);
      return 0;
    }
    handles.push_back(handle);
  }

  auto insert_size = size;
  auto insert_addr = addr;

  auto merge_left = [&insert_size, &insert_addr, &handles](std::map<DeviceMemPtr, VmmSegment>::iterator it) {
    insert_size += it->second.size;
    insert_addr = it->first;
    handles.insert(handles.begin(), it->second.handles.begin(), it->second.handles.end());
  };

  auto merge_right = [&insert_size, &handles](std::map<DeviceMemPtr, VmmSegment>::iterator it) {
    insert_size += it->second.size;
    handles.insert(handles.end(), it->second.handles.begin(), it->second.handles.end());
  };

  std::vector<std::map<DeviceMemPtr, VmmSegment>::iterator> need_erase;
  auto it = vmm_map_.upper_bound(addr);
  if (it != vmm_map_.end()) {
    if (AddressOffset(addr, size) == it->first) {
      // merge with right
      merge_right(it);
      need_erase.push_back(it);
    }
    if (AddressOffset(addr, size) > it->first) {
      MS_LOG(ERROR) << "There is an address overlap, " << addr << ", " << size << ", " << it->first << ", "
                    << it->second.size;
      UmapAndReleaseHandles(addr, handles);
      return 0;
    }
  }
  if (it != vmm_map_.begin()) {
    auto pre_it = it;
    --pre_it;
    if (AddressOffset(pre_it->first, pre_it->second.size) == addr) {
      merge_left(pre_it);
      need_erase.push_back(pre_it);
    }
    if (AddressOffset(pre_it->first, pre_it->second.size) > addr) {
      MS_LOG(ERROR) << "There is an address overlap, " << pre_it->first << ", " << pre_it->second.size << ", " << addr
                    << ", " << size;
      UmapAndReleaseHandles(addr, handles);
      return 0;
    }
  }
  for (auto &erase_it : need_erase) {
    vmm_map_.erase(erase_it);
  }
  vmm_map_[insert_addr] = {insert_size, handles};
  return size;
}

size_t AscendVmmAdapter::AllocDeviceMem(size_t size, DeviceMemPtr *addr) {
  MS_EXCEPTION_IF_NULL(addr);
  size_t align_size = GetRoundUpAlignSize(size);
  MS_LOG(INFO) << "VMM AllocDeviceMem size:" << size << ", align_size:" << align_size;
  // aclrtReserveMemAddress
  auto ret = CALL_ASCEND_API(aclrtReserveMemAddress, addr, align_size, 0, nullptr, 1);
  all_reserve_mems_.push_back(*addr);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "Reserve memory address failed.";
    return 0;
  }
  return align_size;
}

size_t AscendVmmAdapter::EagerFreeDeviceMem(const DeviceMemPtr addr, const size_t size) {
  MS_LOG(DEBUG) << "VMM EagerFreeDeviceMem size:" << size << ", addr:" << addr;
  auto handle_size = GetHandleSize(size);
  auto key_addr = FindVmmSegment(addr);
  if (key_addr == nullptr) {
    MS_LOG(ERROR) << "Can not find the vmm segment.";
    return 0;
  }
  auto it = vmm_map_.find(key_addr);
  if (it == vmm_map_.end()) {
    MS_LOG(ERROR) << "Can not find the vmm segment.";
    return 0;
  }
  if (it->second.size < size) {
    MS_LOG(ERROR) << "The size is bigger than the vmm segment.";
    return 0;
  }
  auto offset = CalAddressOffset(addr, key_addr);
  auto left_reserve_handle_size = offset / kVmmAlignSize;
  std::vector<aclrtDrvMemHandle> left_reserve_handles;
  std::vector<aclrtDrvMemHandle> unmap_handles;
  std::vector<aclrtDrvMemHandle> right_reserve_handles;
  // | ---- left_reserve_handles -- | -- unmap_handles -- | ---- right_reserve_handles -- |
  for (size_t i = 0; i < it->second.handles.size(); i++) {
    if (i < left_reserve_handle_size) {
      left_reserve_handles.push_back(it->second.handles[i]);
    } else if (i < left_reserve_handle_size + handle_size) {
      unmap_handles.push_back(it->second.handles[i]);
    } else {
      right_reserve_handles.push_back(it->second.handles[i]);
    }
  }
  auto vmm_seg_size = it->second.size;
  MS_EXCEPTION_IF_CHECK_FAIL(
    (left_reserve_handles.size() + unmap_handles.size() + right_reserve_handles.size()) == it->second.handles.size(),
    "The size of handles is not equal to the size of vmm segment.");
  MS_EXCEPTION_IF_CHECK_FAIL(
    offset % kVmmAlignSize == 0 && size % kVmmAlignSize == 0 && (vmm_seg_size - offset - size) % kVmmAlignSize == 0,
    "The offset and size must be multiple of 2MB.");
  MS_EXCEPTION_IF_CHECK_FAIL(offset / kVmmAlignSize == left_reserve_handles.size(),
                             "The size of left_reserve_handles is not equal to the offset.");
  MS_EXCEPTION_IF_CHECK_FAIL(size / kVmmAlignSize == unmap_handles.size(),
                             "The size of unmap_handles is not equal to the size.");
  MS_EXCEPTION_IF_CHECK_FAIL((vmm_seg_size - offset - size) / kVmmAlignSize == right_reserve_handles.size(),
                             "The size of right_reserve_handles is not equal to the right size.");
  vmm_map_.erase(it);
  if (!left_reserve_handles.empty()) {
    vmm_map_[key_addr] = {offset, left_reserve_handles};
  }
  if (!right_reserve_handles.empty()) {
    vmm_map_[AddressOffset(addr, size)] = {vmm_seg_size - offset - size, right_reserve_handles};
  }
  UmapAndReleaseHandles(addr, unmap_handles);
  return size;
}
}  // namespace ascend
}  // namespace device
}  // namespace mindspore
