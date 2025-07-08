/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "common/device_address.h"
#include "common/format_utils.h"
#include "runtime/device/res_manager/hal_res_base.h"

namespace mindspore {
namespace device {
DevicePtrDeleterMakerFunc g_deleter_func[static_cast<int>(device::DeviceType::kDeviceEnd)];
MS_CORE_API void SetDevicePtrDeleterMaker(device::DeviceType device_type, DevicePtrDeleterMakerFunc &&func) {
  MS_LOG(DEBUG) << "Resigter device ptr deleter function for device type:" << device::GetDeviceNameByType(device_type);
  g_deleter_func[static_cast<int>(device_type)] = func;
}

using ContinuousDeviceAddressesPtr = std::shared_ptr<std::vector<std::weak_ptr<DeviceAddress>>>;

GraphDataInfoPtr DeviceAddress::graph_data_info() const { return graph_data_info_; }
void DeviceAddress::set_graph_data_info(const GraphDataInfoPtr &graph_data_info) { graph_data_info_ = graph_data_info; }
void DeviceAddress::new_graph_data_info() {
  if (graph_data_info_) {
    return;
  }
  graph_data_info_ = std::make_shared<GraphDataInfo>();
}

DeviceAddress::DeviceAddress() {
  address_common_ = std::make_shared<AddressCommon>();
  SetDevicePtrDeleter();
}
DeviceAddress::DeviceAddress(const AddressCommonPtr &address_common) : address_common_(address_common) {
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(void *ptr, size_t size) {
  address_common_ = std::make_shared<AddressCommon>(ptr, size);
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(void *ptr, size_t size, const string &format, TypeId type_id) {
  address_common_ = std::make_shared<AddressCommon>();
  address_common_->pointer_ref_count_->set_ptr(ptr);
  address_common_->size_ = size;
  address_common_->dtype_id_ = type_id;
  address_common_->format_ = kernel::GetFormatFromStrToEnum(format);
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id,
                             const KernelWithIndex &node_index) {
  new_graph_data_info();
  graph_data_info_->node_index_ = node_index;
  address_common_ = std::make_shared<AddressCommon>();
  address_common_->pointer_ref_count_->set_ptr(ptr);
  address_common_->size_ = size;
  address_common_->dtype_id_ = type_id;
  address_common_->format_ = kernel::GetFormatFromStrToEnum(format);
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(void *ptr, size_t size, const std::string &device_name, uint32_t device_id) {
  address_common_ = std::make_shared<AddressCommon>();
  address_common_->pointer_ref_count_->set_ptr(ptr);
  address_common_->size_ = size;
  address_common_->device_type_ = device::GetDeviceTypeByName(device_name);
  address_common_->device_id_ = device_id;
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(void *ptr, size_t size, const string &format, TypeId type_id,
                             const std::string &device_name, uint32_t device_id) {
  address_common_ = std::make_shared<AddressCommon>();
  address_common_->pointer_ref_count_->set_ptr(ptr);
  address_common_->size_ = size;
  address_common_->device_type_ = device::GetDeviceTypeByName(device_name);
  address_common_->dtype_id_ = type_id;
  address_common_->format_ = kernel::GetFormatFromStrToEnum(format);
  address_common_->device_id_ = device_id;
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(void *ptr, size_t size, const ShapeVector &shape_vector, const Format &format,
                             TypeId type_id, const std::string &device_name, uint32_t device_id, uint32_t stream_id) {
  address_common_ = std::make_shared<AddressCommon>(ptr, size, shape_vector, format, type_id,
                                                    device::GetDeviceTypeByName(device_name), device_id, stream_id);
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id,
                             const KernelWithIndex &node_index, const std::string &device_name, uint32_t device_id) {
  new_graph_data_info();
  graph_data_info_->node_index_ = node_index;
  address_common_ = std::make_shared<AddressCommon>();
  address_common_->pointer_ref_count_->set_ptr(ptr);
  address_common_->size_ = size;
  address_common_->device_type_ = device::GetDeviceTypeByName(device_name);
  address_common_->dtype_id_ = type_id;
  address_common_->format_ = kernel::GetFormatFromStrToEnum(format);
  address_common_->device_id_ = device_id;
  SetDevicePtrDeleter();
}

DeviceAddress::DeviceAddress(const DeviceAddress &device_address) {
  address_common_ = std::make_shared<AddressCommon>(*(device_address.address_common_));
  graph_data_info_ = device_address.graph_data_info();
  padding_type_ = device_address.padding_type();
  is_view_ = device_address.is_view();
  deleter_ = device_address.deleter();
  host_shape_ = device_address.host_shape();
  SetDevicePtrDeleter();
}

DeviceAddress::~DeviceAddress() {
  if (IS_OUTPUT_ON(mindspore::kDebug) && address_common_ != nullptr && address_common_->pointer_ref_count_ != nullptr &&
      address_common_->pointer_ref_count_->new_ref_count() != SIZE_MAX && GetPtr() != nullptr) {
    MS_LOG(DEBUG) << "Maybe memory leak detect in device address:" << ToString();
  }
  if (!from_mem_pool() && deleter_ && GetDevicePtr() != nullptr) {
    deleter_(static_cast<uint8_t *>(GetDevicePtr()));
    SetDevicePtr(nullptr);
  } else {
    address_common_->pointer_ref_count_ = nullptr;
  }
}

std::string DeviceAddress::ToString() const {
  std::ostringstream ofs;
  ofs << this << " device type:" << GetDeviceType() << " address common:" << address_common_;
  if (address_common_ != nullptr) {
    ofs << " " << address_common_->ToString();
  }
  ofs << " device address deleter:" << (deleter_ != nullptr);
  if (graph_data_info_) {
    ofs << " " << graph_data_info_->ToString();
  }
  return ofs.str();
}

const void *DeviceAddress::GetPtr() const { return GetDevicePtr(); }

void DeviceAddress::set_ptr(void *ptr) {
  address_common_->pointer_ref_count_->set_ptr(ptr);
  if (ptr != nullptr && graph_data_info_ != nullptr) {
    graph_data_info_->status_ = DeviceAddressStatus::kInDevice;
  }
}

size_t DeviceAddress::GetSize() const {
  if (address_common_ && address_common_->tensor_storage_info_ &&
      (address_common_->tensor_storage_info_->ori_size != 0)) {
    return address_common_->tensor_storage_info_->ori_size;
  }
  return size();
}

void DeviceAddress::SetSize(size_t size) { address_common_->size_ = size; }

std::string DeviceAddress::format() const { return kernel::GetFormatFromEnumToStr(address_common_->format_); }

void DeviceAddress::set_format(const std::string &format) {
  address_common_->format_ = kernel::GetFormatFromStrToEnum(format);
}

const std::string &DeviceAddress::padding_type() const { return padding_type_; }

void DeviceAddress::set_padding_type(const std::string &padding_type) { padding_type_ = padding_type; }

TypeId DeviceAddress::type_id() const { return address_common_->dtype_id_; }

void DeviceAddress::set_type_id(TypeId type_id) { address_common_->dtype_id_ = type_id; }

bool DeviceAddress::from_mem_pool() const { return address_common_->pointer_ref_count_->from_mem_pool(); }

void DeviceAddress::set_from_mem_pool(bool from_mem_pool) const {
  address_common_->pointer_ref_count_->set_from_mem_pool(from_mem_pool);
}

void DeviceAddress::set_communication_ptr(uint8_t *communication_ptr) { MS_LOG(EXCEPTION) << "Not implemented error."; }

bool DeviceAddress::is_ptr_persisted() const { return address_common_->pointer_ref_count_->is_ptr_persisted(); }

void DeviceAddress::set_is_ptr_persisted(bool is_ptr_persisted) {
  address_common_->pointer_ref_count_->set_is_ptr_persisted(is_ptr_persisted);
}

bool DeviceAddress::from_persistent_mem() const { return from_persistent_mem_; }

void DeviceAddress::set_from_persistent_mem(bool from_persistent_mem) { from_persistent_mem_ = from_persistent_mem; }

bool DeviceAddress::need_recycle() const { return need_recycle_; }

void DeviceAddress::set_need_recycle(bool need_recycle) { need_recycle_ = need_recycle; }

void DeviceAddress::set_status(DeviceAddressStatus status) {
  if (graph_data_info_) {
    graph_data_info_->status_ = status;
  }
}

DeviceAddressStatus DeviceAddress::status() const {
  MS_EXCEPTION_IF_NULL(graph_data_info_);
  return graph_data_info_->status_;
}

void *DeviceAddress::GetMutablePtr() const { return GetDevicePtr(); }

const ShapeVector &DeviceAddress::GetShapeVector() const { return address_common_->shape_vector_; }

void DeviceAddress::SetShapeVector(const ShapeVector &shape_vector) { address_common_->shape_vector_ = shape_vector; }

const TensorStorageInfoPtr DeviceAddress::GetTensorStorageInfo() const {
  if (address_common_ == nullptr) {
    return nullptr;
  }

  return address_common_->tensor_storage_info_;
}

void DeviceAddress::set_tensor_storage_info(const TensorStorageInfoPtr &tensor_storage_info) {
  address_common_->tensor_storage_info_ = tensor_storage_info;
}

device::DeviceType DeviceAddress::GetDeviceType() const { return address_common_->device_type_; }
void DeviceAddress::SetDeviceType(const device::DeviceType &device_type) {
  address_common_->device_type_ = device_type;
}

uint32_t DeviceAddress::device_id() const { return address_common_->device_id_; }
void DeviceAddress::set_device_id(uint32_t device_id) { address_common_->device_id_ = device_id; }

void DeviceAddress::set_stream_id(uint32_t stream_id) { address_common_->stream_id_ = stream_id; }

const uint32_t DeviceAddress::stream_id() const { return address_common_->stream_id_; }

bool DeviceAddress::managed_by_somas() const {
  if (graph_data_info_) {
    return graph_data_info_->managed_by_somas_;
  }
  return false;
}

void DeviceAddress::set_managed_by_somas(bool managed_by_somas) {
  if (graph_data_info_) {
    graph_data_info_->managed_by_somas_ = managed_by_somas;
  }
}

void DeviceAddress::AddHeldByNode(const std::weak_ptr<ValueNode> &value_node) {
  if (graph_data_info_) {
    (void)graph_data_info_->held_by_nodes_.emplace_back(value_node);
  }
}

std::vector<std::weak_ptr<ValueNode>> DeviceAddress::held_by_nodes() const {
  MS_EXCEPTION_IF_NULL(graph_data_info_);
  return graph_data_info_->held_by_nodes_;
}

void DeviceAddress::ClearHeldByNodes() {
  if (graph_data_info_) {
    graph_data_info_->held_by_nodes_.clear();
  }
}

void DeviceAddress::SetNodeIndex(const AnfNodePtr &node, size_t out_index) {
  if (graph_data_info_) {
    graph_data_info_->node_index_ = {node, out_index};
  }
}

KernelWithIndex DeviceAddress::GetNodeIndex() const {
  MS_EXCEPTION_IF_NULL(graph_data_info_);
  return graph_data_info_->node_index_.first.expired()
           ? KernelWithIndex{nullptr, graph_data_info_->node_index_.second}
           : KernelWithIndex{graph_data_info_->node_index_.first.lock(), graph_data_info_->node_index_.second};
}

void DeviceAddress::IncreaseNewRefCount(const std::string &op_name, size_t i) {
  address_common_->pointer_ref_count_->IncreaseNewRefCount(i);
  MS_LOG(DEBUG) << "Op:" << op_name << " increase new ref count for device address:" << ToString();
}

void DeviceAddress::IncreaseNewRefCount(size_t i) { address_common_->pointer_ref_count_->IncreaseNewRefCount(i); }

size_t DeviceAddress::DecreaseNewRefCount(const std::string &op_name) {
  size_t ref_count = address_common_->pointer_ref_count_->DecreaseNewRefCount();
  MS_LOG(DEBUG) << "Op:" << op_name << " decrease new ref count for device address:" << ToString();
  return ref_count;
}

void DeviceAddress::set_new_ref_count(size_t new_ref_count) const {
  address_common_->pointer_ref_count_->set_new_ref_count(new_ref_count);
}

size_t DeviceAddress::new_ref_count() const { return address_common_->pointer_ref_count_->new_ref_count(); }

void DeviceAddress::set_original_ref_count(size_t original_ref_count) const {
  address_common_->pointer_ref_count_->set_original_ref_count(original_ref_count);
}

size_t DeviceAddress::original_ref_count() const { return address_common_->pointer_ref_count_->original_ref_count(); }

void DeviceAddress::set_ref_count(size_t ref_count) const {
  address_common_->pointer_ref_count_->set_ref_count(ref_count);
}

size_t DeviceAddress::ref_count() const { return address_common_->pointer_ref_count_->ref_count(); }

void DeviceAddress::set_ref_count_without_hold(const PointerRefCountPtr &ptr_ref_cnt) {
  if (ptr_ref_cnt == nullptr || address_common_ == nullptr || address_common_->pointer_ref_count_ == nullptr) {
    return;
  }
  address_common_->pointer_ref_count_->set_ptr(ptr_ref_cnt->ptr());
  address_common_->pointer_ref_count_->set_from_mem_pool(ptr_ref_cnt->from_mem_pool());
  address_common_->pointer_ref_count_->set_original_ref_count(ptr_ref_cnt->original_ref_count());
  address_common_->pointer_ref_count_->set_ref_count(ptr_ref_cnt->ref_count());
  address_common_->pointer_ref_count_->set_dynamic_ref_count(ptr_ref_cnt->dynamic_ref_count());
  address_common_->pointer_ref_count_->set_deleter(ptr_ref_cnt->deleter());
  address_common_->pointer_ref_count_->set_allocator(ptr_ref_cnt->allocator());
  address_common_->pointer_ref_count_->set_is_ptr_persisted(ptr_ref_cnt->is_ptr_persisted());
  address_common_->pointer_ref_count_->set_new_ref_count(ptr_ref_cnt->new_ref_count());
}

void DeviceAddress::ResetRefCount() { address_common_->pointer_ref_count_->ResetRefCount(); }

void DeviceAddress::IncreaseOriginalRefCount() {
  if (original_ref_count() < SIZE_MAX) {
    address_common_->pointer_ref_count_->IncreaseOriginalRefCount();
  }
}

void DeviceAddress::DecreaseOriginalRefCount() {
  if ((original_ref_count() < SIZE_MAX) && (original_ref_count() > 0)) {
    address_common_->pointer_ref_count_->DecreaseOriginalRefCount();
  }
}

void DeviceAddress::IncreaseRefCount(size_t increase_cnt) {
  address_common_->pointer_ref_count_->IncreaseRefCount(increase_cnt);
}

size_t DeviceAddress::DecreaseRefCount() { return address_common_->pointer_ref_count_->DecreaseRefCount(); }

void DeviceAddress::set_dynamic_ref_count(int32_t dynamic_ref_count) {
  address_common_->pointer_ref_count_->set_dynamic_ref_count(dynamic_ref_count);
}

int32_t DeviceAddress::dynamic_ref_count() const { return address_common_->pointer_ref_count_->dynamic_ref_count(); }

void DeviceAddress::IncreaseDynamicRefCount(const std::string &op_object, int32_t increase_cnt) {
  address_common_->pointer_ref_count_->IncreaseDynamicRefCount(op_object, increase_cnt);
}

void DeviceAddress::IncreaseDynamicRefCount(const std::string &op_object) {
  address_common_->pointer_ref_count_->IncreaseDynamicRefCount(op_object);
}

int32_t DeviceAddress::DecreaseDynamicRefCount(const std::string &op_object) {
  return address_common_->pointer_ref_count_->DecreaseDynamicRefCount(op_object);
}

bool DeviceAddress::IsPtrValid() const {
  if (GetDevicePtr() != nullptr) {
    return true;
  }
  if (hete_info() == nullptr) {
    return false;
  }
  return hete_info()->host_ptr_ != nullptr || !hete_info()->file_name_.empty();
}

bool DeviceAddress::IsNotNeedAlloc() const {
  return IsPtrValid() || TEST_FLAG(flag(), device::kDeviceAddressFlagNotUsed);
}

bool DeviceAddress::IsNotNeedAllocWOLock() const {
  return (GetDevicePtr() != nullptr) || TEST_FLAG(flag(), device::kDeviceAddressFlagNotUsed);
}

// Return the valid device ptr.
void *DeviceAddress::GetValidPtr(size_t) {
  MS_EXCEPTION_IF_NULL(graph_data_info_);
  if (user_data() == nullptr || (!graph_data_info_->need_sync_user_data_)) {
    return GetDevicePtr();
  }
  std::lock_guard<std::mutex> lock(ptr_mutex_);
  if (!graph_data_info_->need_sync_user_data_) {
    return GetDevicePtr();
  }
  auto sync_handler = user_data()->get<SyncUserDataHandler>(kSyncUserDataHandler);
  if (sync_handler == nullptr) {
    MS_LOG(WARNING) << "For device address:" << this << ", the sync user data handler is null.";
    return GetDevicePtr();
  }
  (*sync_handler)(this);
  graph_data_info_->need_sync_user_data_ = false;
  return GetDevicePtr();
}

void DeviceAddress::Swap(DeviceAddress *other) {
  MS_EXCEPTION_IF_NULL(other);
  if (other == this) {
    return;
  }
  other->SetDevicePtr(GetDevicePtr());

  other->set_from_mem_pool(this->from_mem_pool());
  other->set_deleter(deleter());
  MS_EXCEPTION_IF_NULL(graph_data_info_);
  other->set_need_sync_user_data(graph_data_info_->need_sync_user_data_);
  SetDevicePtr(nullptr);
  this->set_from_mem_pool(false);
  deleter_ = nullptr;
  set_managed_by_somas(other->managed_by_somas());
}

UserDataPtr DeviceAddress::user_data() const {
  if (graph_data_info_) {
    return graph_data_info_->user_data_;
  }
  return nullptr;
}

void DeviceAddress::set_user_data(const UserDataPtr &user_data) {
  if (graph_data_info_) {
    graph_data_info_->user_data_ = user_data;
  }
}

const ShapeVector &DeviceAddress::host_shape() const { return host_shape_; }

void DeviceAddress::set_host_shape(const ShapeVector &host_shape) { host_shape_ = host_shape; }

HeterogeneousInfoPtr DeviceAddress::hete_info() const {
  if (graph_data_info_) {
    return graph_data_info_->hete_info_;
  }
  return nullptr;
}

void DeviceAddress::set_hete_info(HeterogeneousInfoPtr hete_info) {
  if (graph_data_info_) {
    graph_data_info_->hete_info_ = hete_info;
  }
}

size_t DeviceAddress::flag() const {
  if (graph_data_info_) {
    return graph_data_info_->flag_;
  }
  return 0;
}

void DeviceAddress::set_flag(size_t flag) {
  if (graph_data_info_) {
    graph_data_info_->flag_ = flag;
  }
}

void DeviceAddress::UpdateFlag(size_t flag) {
  if (graph_data_info_) {
    SET_FLAG(graph_data_info_->flag_, flag);
  }
}

void DeviceAddress::ClearFlag(size_t flag) {
  if (graph_data_info_) {
    CLEAR_FLAG(graph_data_info_->flag_, flag);
  }
}

std::pair<AnfNodeWeakPtr, size_t> DeviceAddress::node_index() const {
  MS_EXCEPTION_IF_NULL(graph_data_info_);
  return graph_data_info_->node_index_;
}

void DeviceAddress::set_deleter(const std::function<void(uint8_t *)> &deleter) { deleter_ = deleter; }

void DeviceAddress::SetPointerRefCountDeleter(std::function<void(void *, bool)> &&deleter) {
  pointer_ref_count()->set_deleter(deleter);
}

std::function<void(uint8_t *)> DeviceAddress::deleter() const { return deleter_; }

bool DeviceAddress::need_sync_user_data() {
  if (graph_data_info_) {
    return graph_data_info_->need_sync_user_data_;
  }
  return false;
}

void DeviceAddress::set_need_sync_user_data(bool need_sync_user_data) {
  if (graph_data_info_) {
    graph_data_info_->need_sync_user_data_ = need_sync_user_data;
  }
}

const PointerRefCountPtr &DeviceAddress::pointer_ref_count() const { return address_common_->pointer_ref_count_; }

void DeviceAddress::set_pointer_ref_count(const PointerRefCountPtr &ptr_ref_cnt) {
  MS_EXCEPTION_IF_NULL(ptr_ref_cnt);
  address_common_->pointer_ref_count_ = ptr_ref_cnt;
}

void DeviceAddress::set_is_view(bool is_view) { is_view_ = is_view; }

bool DeviceAddress::is_view() const { return is_view_; }

AddressCommonPtr DeviceAddress::address_common() const { return address_common_; }
void DeviceAddress::set_address_common(const AddressCommonPtr &address_common) { address_common_ = address_common; }

DeviceAddressPtr DeviceAddress::CloneDeviceAddress() { return std::make_shared<DeviceAddress>(*this); }

void DeviceAddress::set_data(tensor::TensorDataPtr &&data) {
  if (GetDeviceType() == device::DeviceType::kCPU) {
    data_ = std::move(data);
  } else {
    MS_LOG(DEBUG) << "Skip device address set_data";
  }
}

const tensor::TensorDataPtr &DeviceAddress::data() const {
  if (GetDeviceType() == device::DeviceType::kCPU) {
    return data_;
  } else {
    MS_LOG(EXCEPTION) << "Not implement exception";
  }
}

bool DeviceAddress::has_data() const {
  if (GetDeviceType() == device::DeviceType::kCPU) {
    return data_ != nullptr;
  } else {
    return false;
  }
}

namespace {
DevicePtrDeleterMakerFunc GetDevicePtrDeleterMaker(device::DeviceType device_type) {
  auto maker = g_deleter_func[static_cast<int>(device_type)];
  if (maker == nullptr) {
    MS_LOG(EXCEPTION) << "Get device ptr deleter function failed, device type: "
                      << device::GetDeviceNameByType(device_type);
  }
  return maker;
}
}  // namespace

void DeviceAddress::SetDevicePtrDeleter() {
  if (address_common_ == nullptr || address_common_->pointer_ref_count_ == nullptr) {
    return;
  }

  address_common_->pointer_ref_count_->set_deleter(GetDevicePtrDeleterMaker(this->GetDeviceType()));
}

void DeviceAddress::ClearDeviceMemory() {
  if (address_common_ == nullptr || address_common_->pointer_ref_count_ == nullptr) {
    return;
  }
  auto deleter = address_common_->pointer_ref_count_->deleter();
  if (GetDevicePtr() != nullptr && from_mem_pool() && deleter) {
    deleter(GetDevicePtr(), from_mem_pool());
    SetDevicePtr(nullptr);
  }
}
}  // namespace device
}  // namespace mindspore
