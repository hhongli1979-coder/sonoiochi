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

#include "plugin/device/ascend/hal/device/ascend_launch_contiguous.h"
#include "transform/graph_ir/op_adapter_map.h"
#include "plugin/device/ascend/kernel/acl/acl_kernel_mod.h"
#include "plugin/device/ascend/hal/device/ascend_launch_transdata.h"
#include "runtime/device/ms_device_shape_transfer.h"

namespace mindspore::device::ascend {
kernel::AddressPtr MallocMemoryForDeviceAddress(const device::DeviceAddressPtr &device_address,
                                                const device::DeviceContext *device_context) {
  if (!device_address) {
    return std::make_shared<kernel::Address>();
  }
  if (device_address->GetPtr() == nullptr) {
    if (!device_context->device_res_manager_->AllocateMemory(device_address.get())) {
      MS_LOG(EXCEPTION) << "Allocate device memory failed!";
    }
  }

  return std::make_shared<kernel::Address>(device_address->GetMutablePtr(), device_address->GetSize());
}

bool IdentityFunc(const DeviceAddressPtr &input_address, const TensorStorageInfoPtr &input_storage_info,
                  const DeviceAddressPtr &output_address, const device::DeviceContext *device_context,
                  void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(input_storage_info);
  MS_EXCEPTION_IF_NULL(input_address);
  MS_EXCEPTION_IF_NULL(output_address);

  auto input = MallocMemoryForDeviceAddress(input_address, device_context);
  auto output = MallocMemoryForDeviceAddress(output_address, device_context);

  auto prim = std::make_shared<Primitive>(transform::kNameIdentity);
  std::vector<std::string> input_device_formats = {input_address->format()};
  auto output_device_formats = {output_address->format()};
  auto input_device_types = {input_address->type_id()};
  auto output_device_types = {output_address->type_id()};
  kernel::AclKernelModPtr identity_kernel = std::make_shared<kernel::AclKernelMod>();

  auto node_idx = input_address->GetNodeIndex();
  int64_t groups = 1;
  if (node_idx.first != nullptr) {
    groups = common::AnfAlgo::GetAttrGroups(node_idx.first, node_idx.second);
  }
  prim->set_attr(kAttrFracZGroup, MakeValue(static_cast<int64_t>(groups)));
  identity_kernel->SetPrimitive(prim);
  identity_kernel->SetDeviceInfo(input_device_formats, output_device_formats, input_device_types, output_device_types);
  identity_kernel->PackageInput(0, input_address->format(), &input_storage_info->ori_shape);
  identity_kernel->PackageOutput(0, input_storage_info->shape);

  MS_LOG(DEBUG) << "Begin launch kernel: " << prim->name();
  auto ret = identity_kernel->Launch({input}, std::vector<AddressPtr>{}, {output}, stream_ptr);
  MS_LOG(DEBUG) << "End launch kernel: " << prim->name();
  if (!ret) {
    MS_LOG(ERROR) << "Launch kernel failed, kernel full name: " << prim->name();
  }
  return ret;
}

bool AsStridedFunc(const DeviceAddressPtr &input_address, const TensorStorageInfoPtr &input_storage_info,
                   const DeviceAddressPtr &output_address, const device::DeviceContext *device_context,
                   void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(input_storage_info);

  auto input = MallocMemoryForDeviceAddress(input_address, device_context);
  auto output = MallocMemoryForDeviceAddress(output_address, device_context);

  auto prim = std::make_shared<Primitive>(transform::kNameAsStrided);
  prim->set_attr("size", MakeValue(input_storage_info->shape));
  prim->set_attr("stride", MakeValue(input_storage_info->strides));
  prim->set_attr("storage_offset", MakeValue(static_cast<int64_t>(input_storage_info->storage_offset)));

  std::vector<std::string> input_device_formats = {input_address->format(), kOpFormat_DEFAULT, kOpFormat_DEFAULT,
                                                   kOpFormat_DEFAULT};
  auto output_device_formats = {output_address->format()};
  auto input_device_types = {input_address->type_id(), kNumberTypeInt64, kNumberTypeInt64, kNumberTypeInt64};
  auto output_device_types = {output_address->type_id()};
  kernel::AclKernelModPtr as_strided_kernel = std::make_shared<kernel::AclKernelMod>();
  as_strided_kernel->SetPrimitive(prim);
  as_strided_kernel->SetDeviceInfo(input_device_formats, output_device_formats, input_device_types,
                                   output_device_types);
  ShapeVector size_shape = {static_cast<int64_t>(input_storage_info->shape.size())};
  ShapeVector strides_shape = {static_cast<int64_t>(input_storage_info->strides.size())};
  ShapeVector storage_offset_shape = {1};

  as_strided_kernel->PackageInput(0, input_address->format(), &input_storage_info->ori_shape);
  as_strided_kernel->PackageInput(1, kOpFormat_DEFAULT, &size_shape);
  as_strided_kernel->PackageInput(2, kOpFormat_DEFAULT, &strides_shape);
  as_strided_kernel->PackageInput(3, kOpFormat_DEFAULT, &storage_offset_shape);
  as_strided_kernel->PackageOutput(0, input_storage_info->shape);

  MS_LOG(DEBUG) << "Begin launch kernel: " << prim->name();
  auto ret = as_strided_kernel->Launch({input}, std::vector<AddressPtr>{}, {output}, stream_ptr);
  MS_LOG(DEBUG) << "End launch kernel: " << prim->name();
  if (!ret) {
    MS_LOG(ERROR) << "Launch kernel failed, kernel full name: " << prim->name();
  }
  return ret;
}

bool ViewCopyFunc(const DeviceAddressPtr &input_address, const TensorStorageInfoPtr &input_storage_info,
                  const DeviceAddressPtr &output_address, const device::DeviceContext *device_context,
                  void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(input_storage_info);

  auto input = MallocMemoryForDeviceAddress(input_address, device_context);
  auto output = MallocMemoryForDeviceAddress(output_address, device_context);

  auto prim = std::make_shared<Primitive>(transform::kNameViewCopy);
  // 需要改一下
  prim->set_attr("dst_size", MakeValue(input_storage_info->shape));
  std::vector<int64_t> dst_stride = {2, 1};
  prim->set_attr("dst_stride", MakeValue(dst_stride));
  std::vector<int64_t> dst_storage_offset = {0};
  prim->set_attr("dst_storage_offset", MakeValue(dst_storage_offset));
  prim->set_attr("src_size", MakeValue(input_storage_info->ori_shape));
  prim->set_attr("src_stride", MakeValue(input_storage_info->strides));
  std::vector<int64_t> src_storage_offset = {static_cast<int64_t>(input_storage_info->storage_offset)};
  prim->set_attr("src_storage_offset", MakeValue(src_storage_offset));

  // std::vector<std::string> input_device_formats = {output_address->format(), kOpFormat_DEFAULT, kOpFormat_DEFAULT,
  //                                                  kOpFormat_DEFAULT,        input_address->format(),
  //                                                  kOpFormat_DEFAULT, kOpFormat_DEFAULT,        kOpFormat_DEFAULT};
  std::vector<std::string> input_device_formats = {output_address->format(), input_address->format()};
  auto output_device_formats = {output_address->format()};
  // auto input_device_types = {output_address->type_id(), kNumberTypeInt64, kNumberTypeInt64, kNumberTypeInt64,
  //                            input_address->type_id(),  kNumberTypeInt64, kNumberTypeInt64, kNumberTypeInt64};
  auto input_device_types = {output_address->type_id(), input_address->type_id()};
  auto output_device_types = {output_address->type_id()};
  kernel::AclKernelModPtr view_copy_kernel = std::make_shared<kernel::AclKernelMod>();
  view_copy_kernel->SetPrimitive(prim);
  view_copy_kernel->SetDeviceInfo(input_device_formats, output_device_formats, input_device_types, output_device_types);
  // ShapeVector dst_size_shape = {static_cast<int64_t>(input_storage_info->shape.size())};
  // ShapeVector dst_strides_shape = {static_cast<int64_t>(input_storage_info->strides.size())};
  // int64_t tmp_storage_offset_shape = 1;
  // ShapeVector storage_offset_shape = {tmp_storage_offset_shape};
  // ShapeVector src_size_shape = {static_cast<int64_t>(input_storage_info->ori_shape.size())};
  // ShapeVector src_strides_shape = {static_cast<int64_t>(input_storage_info->ori_strides.size())};

  view_copy_kernel->PackageInput(0, output_address->format(), &input_storage_info->shape);
  // view_copy_kernel->PackageInput(1, kOpFormat_DEFAULT, &dst_size_shape);
  // view_copy_kernel->PackageInput(2, kOpFormat_DEFAULT, &dst_strides_shape);
  // view_copy_kernel->PackageInput(3, kOpFormat_DEFAULT, &storage_offset_shape);
  view_copy_kernel->PackageInput(1, input_address->format(), &input_storage_info->ori_shape);
  // view_copy_kernel->PackageInput(5, kOpFormat_DEFAULT, &src_size_shape);
  // view_copy_kernel->PackageInput(6, kOpFormat_DEFAULT, &src_strides_shape);
  // view_copy_kernel->PackageInput(7, kOpFormat_DEFAULT, &storage_offset_shape);
  view_copy_kernel->PackageOutput(0, input_storage_info->shape);

  MS_LOG(DEBUG) << "Begin launch kernel: " << prim->name();
  auto ret = view_copy_kernel->Launch({output, input}, std::vector<AddressPtr>{}, {output}, stream_ptr);
  MS_LOG(DEBUG) << "End launch kernel: " << prim->name();
  if (!ret) {
    MS_LOG(ERROR) << "Launch kernel failed, kernel full name: " << prim->name();
  }
  return ret;
}

bool LaunchAsyncCopy(const DeviceAddressPtr &input_address, const TensorStorageInfoPtr &input_storage_info,
                     const DeviceAddressPtr &output_address, const device::DeviceContext *device_context,
                     void *stream_ptr) {
  auto input = MallocMemoryForDeviceAddress(input_address, device_context);
  auto output = MallocMemoryForDeviceAddress(output_address, device_context);

  auto type_size = GetTypeByte(TypeIdToType(input_address->type_id()));
  auto offset_size = input_storage_info->storage_offset * type_size;
  if (output->size + offset_size > input->size) {
    MS_LOG(EXCEPTION) << "storage_offset is invaild, storage_offset:" << input_storage_info->storage_offset
                      << ", type size:" << type_size << ", output->size:" << output->size
                      << ", input->size:" << input->size;
  }

  aclError status = aclrtMemcpyAsync(output->addr, output->size, (static_cast<uint8_t *>(input->addr) + offset_size),
                                     (input->size - offset_size), ACL_MEMCPY_DEVICE_TO_DEVICE, stream_ptr);
  if (status != ACL_ERROR_NONE) {
    MS_LOG(ERROR) << "MemCpyAsync op aclrtMemcpyAsync failed, ret:" << status << " destMax:" << output->size
                  << " count:" << input->size;
    return false;
  }

  return true;
}

bool LaunchTransData(const DeviceAddressPtr &input_address, const TensorStorageInfoPtr &input_storage_info,
                     const DeviceAddressPtr &output_address, const device::DeviceContext *device_context,
                     void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(input_storage_info);
  MS_EXCEPTION_IF_NULL(input_address);
  MS_EXCEPTION_IF_NULL(output_address);
  MS_LOG(DEBUG) << "LaunchTransData begin";

  auto input = MallocMemoryForDeviceAddress(input_address, device_context);
  auto output = MallocMemoryForDeviceAddress(output_address, device_context);

  int64_t groups = 1;
  if (input_address->format() == kOpFormat_FRAC_Z) {
    auto node_idx = input_address->GetNodeIndex();
    if (node_idx.first != nullptr) {
      groups = common::AnfAlgo::GetAttrGroups(node_idx.first, node_idx.second);
    }
  }

  const auto src_format = (input_address->format() == kOpFormat_DEFAULT ? kOpFormat_ND : input_address->format());
  const auto dst_format = (output_address->format() == kOpFormat_DEFAULT ? kOpFormat_ND : output_address->format());

  auto prim = std::make_shared<Primitive>(transform::kNameTransData);
  prim->set_attr(kAttrSrcFormat, MakeValue(src_format));
  prim->set_attr(kAttrDstFormat, MakeValue(dst_format));
  prim->set_attr(kAttrGroups, MakeValue(groups));
  prim->set_attr(kAttrFracZGroup, MakeValue(static_cast<int64_t>(groups)));

  std::vector<std::string> input_device_formats = {input_address->format()};
  auto output_device_formats = {output_address->format()};
  auto input_device_types = {input_address->type_id()};
  auto output_device_types = {output_address->type_id()};
  kernel::AclKernelModPtr transdata_kernel = std::make_shared<kernel::AclKernelMod>();
  transdata_kernel->SetPrimitive(prim);
  transdata_kernel->SetDeviceInfo(input_device_formats, output_device_formats, input_device_types,
                                   output_device_types);
  ShapeVector size_shape = {static_cast<int64_t>(input_storage_info->shape.size())};
  ShapeVector strides_shape = {static_cast<int64_t>(input_storage_info->strides.size())};
  ShapeVector storage_offset_shape = {1};

  transdata_kernel->PackageInput(0, input_address->format(), &input_storage_info->ori_shape);
  transdata_kernel->PackageOutput(0, input_storage_info->shape);

  MS_LOG(DEBUG) << "Begin launch kernel: " << prim->name();
  auto ret = transdata_kernel->Launch({input}, std::vector<AddressPtr>{}, {output}, stream_ptr);
  MS_LOG(DEBUG) << "End launch kernel: " << prim->name();
  if (!ret) {
    MS_LOG(ERROR) << "Launch kernel failed, kernel full name: " << prim->name();
  }

  return true;
}

bool CopyBaseFormatDataDeviceToDevice(const DeviceAddressPtr &input_address,
                                      const TensorStorageInfoPtr &input_storage_info,
                                      const DeviceAddressPtr &output_address,
                                      const device::DeviceContext *device_context, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(input_storage_info);
  MS_EXCEPTION_IF_NULL(input_address);
  MS_EXCEPTION_IF_NULL(output_address);

  if (!input_storage_info->is_contiguous) {
    if (output_address->GetSize() < 32) {
      auto ret = ViewCopyFunc(input_address, input_storage_info, output_address, device_context, stream_ptr);
      if (!ret) {
        MS_LOG(ERROR) << "ViewCopyFunc failed.";
      }
    } else {
      // AsStrided
      auto ret = AsStridedFunc(input_address, input_storage_info, output_address, device_context, stream_ptr);
      if (!ret) {
        MS_LOG(ERROR) << "ViewCopyFunc failed.";
      }
    }
  } else {
    if (input_address->GetSize() == output_address->GetSize()) {
      auto ret = LaunchAsyncCopy(input_address, input_storage_info, output_address, device_context, stream_ptr);
      if (!ret) {
        MS_LOG(ERROR) << "ViewCopyFunc failed.";
      }
    } else {
      auto ret = ViewCopyFunc(input_address, input_storage_info, output_address, device_context, stream_ptr);
      if (!ret) {
        MS_LOG(ERROR) << "ViewCopyFunc failed.";
      }
    }
  }
  return true;
}

bool CopyDataDeviceToDevice(const DeviceAddressPtr &input_address, const TensorStorageInfoPtr &input_storage_info,
                            const DeviceAddressPtr &output_address, const device::DeviceContext *device_context,
                            void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(input_storage_info);
  MS_EXCEPTION_IF_NULL(input_address);

  const auto &ori_format = input_address->format();
  const auto &base_format = trans::FormatHelper::GetBaseFormat(ori_format);
  auto input_for_baseformat_copy = input_address;

  if (false && base_format.empty()) {
    auto tensor_size = SizeOf(input_storage_info->ori_shape) * GetTypeByte(TypeIdToType(input_address->type_id()));
    input_for_baseformat_copy = device_context->device_res_manager_->CreateDeviceAddress(
      nullptr, tensor_size, kOpFormat_DEFAULT, input_address->type_id(), input_storage_info->ori_shape);
    auto ret =
      LaunchTransData(input_address, input_storage_info, input_for_baseformat_copy, device_context, stream_ptr);
    if (!ret) {
      MS_LOG(ERROR) << "LaunchTransData failed.";
      return false;
    }
  } else if (ori_format != base_format) {
    const auto &device_shape =
      trans::TransShapeToDevice(input_storage_info->ori_shape, base_format, input_address->type_id());
    auto tensor_size = SizeOf(device_shape) * GetTypeByte(TypeIdToType(input_address->type_id()));
    input_for_baseformat_copy = device_context->device_res_manager_->CreateDeviceAddress(
      nullptr, tensor_size, base_format, input_address->type_id(), device_shape);
    auto ret = IdentityFunc(input_address, input_storage_info, input_for_baseformat_copy, device_context, stream_ptr);
    if (!ret) {
      MS_LOG(ERROR) << "IdentityFunc failed.";
      return false;
    }
  }

  auto ret = CopyBaseFormatDataDeviceToDevice(input_for_baseformat_copy, input_storage_info, output_address,
                                              device_context, stream_ptr);
  if (!ret) {
    MS_LOG(ERROR) << "CopyBaseFormatDataDeviceToDevice failed.";
  }
  return ret;
}

void RefreshFormat(const TensorStorageInfoPtr &input_storage_info, const DeviceAddressPtr &output_address) {
  if (input_storage_info->dst_device_shape.size() == 4 && output_address->format() == kOpFormat_ND) {
    output_address->set_format(kOpFormat_NCHW);
  } else if (input_storage_info->dst_device_shape.size() != 4 && output_address->format() == kOpFormat_NCHW) {
    output_address->set_format(kOpFormat_ND);
  }
}

bool AscendLaunchContiguous::LaunchContiguous(const DeviceAddressPtr &input_address,
                                              const TensorStorageInfoPtr &input_storage_info,
                                              const DeviceAddressPtr &output_address,
                                              const device::DeviceContext *device_context, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(input_storage_info);
  MS_EXCEPTION_IF_NULL(input_address);
  MS_EXCEPTION_IF_NULL(output_address);

  if (!input_storage_info->is_contiguous) {
    auto ret = CopyDataDeviceToDevice(input_address, input_storage_info, output_address, device_context, stream_ptr);
    if (!ret) {
      MS_LOG(ERROR) << "CopyDataDeviceToDevice failed.";
      return false;
    }
    return true;
  }

  if (input_storage_info->shape == input_storage_info->ori_shape ||
      input_storage_info->strides == input_storage_info->ori_strides) {
    if (input_address->GetSize() == output_address->GetSize() &&
        trans::FormatHelper::IsBaseFormatType(input_address->format())) {
      auto ret = IdentityFunc(input_address, input_storage_info, output_address, device_context, stream_ptr);
      if (!ret) {
        MS_LOG(ERROR) << "IdentityFunc failed.";
        return false;
      }
      RefreshFormat(input_storage_info, output_address);
    } else {
      auto ret = CopyDataDeviceToDevice(input_address, input_storage_info, output_address, device_context, stream_ptr);
      if (!ret) {
        MS_LOG(ERROR) << "CopyDataDeviceToDevice failed.";
        return false;
      }
      RefreshFormat(input_storage_info, output_address);
    }
    return true;
  }

  if (trans::FormatHelper::IsPadded(input_address->format()) && input_storage_info->storage_offset > 0) {
    auto ret = CopyDataDeviceToDevice(input_address, input_storage_info, output_address, device_context, stream_ptr);
    if (!ret) {
      MS_LOG(ERROR) << "CopyDataDeviceToDevice failed.";
    }
    RefreshFormat(input_storage_info, output_address);
    return ret;
  }

  if (input_storage_info->storage_offset > 0) {
    auto ret = LaunchAsyncCopy(input_address, input_storage_info, output_address, device_context, stream_ptr);
    if (!ret) {
      MS_LOG(ERROR) << "LaunchAsyncCopy failed.";
      return ret;
    }
  }

  return true;
}
}  // namespace mindspore::device::ascend
