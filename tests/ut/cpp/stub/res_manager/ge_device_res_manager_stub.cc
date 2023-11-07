#include "plugin/device/ascend/hal/hardware/ge_device_res_manager.h"

namespace mindspore {
namespace device {
namespace ascend {
void GeDeviceResManager::Initialize() {}

void GeDeviceResManager::Destroy() {}

std::vector<void *> GeDeviceResManager::AllocateContinuousMemory(const std::vector<size_t> &size_list) const {
  std::vector<void *> ret;
  return ret;
}

DeviceAddressPtr GeDeviceResManager::CreateDeviceAddress(void *const device_ptr, size_t device_size,
                                                         const string &format, TypeId type_id, const ShapeVector &shape,
                                                         const UserDataPtr &user_data) const {
  return nullptr;
}

bool GeDeviceResManager::BindDeviceToCurrentThread(bool) const { return true; }

void *GeDeviceResManager::AllocateMemory(size_t size) const { return nullptr; }

bool GeDeviceResManager::AllocateMemory(mindspore::device::DeviceAddress *const &) const { return true; }

void GeDeviceResManager::FreeMemory(void *ptr) const { return; }

void GeDeviceResManager::ResetStreamAndCtx(void) { return; }

void GeDeviceResManager::SwapIn(const void *host_ptr, void *device_ptr, size_t mem_size, void *stream) { return; }

void GeDeviceResManager::SwapOut(const void *device_ptr, void *host_ptr, size_t mem_size, void *stream) { return; }

size_t GeDeviceResManager::GetMaxUsedMemorySize() const { return 0; }

bool GeDeviceResManager::CreateStream(size_t *stream_id) const { return true; }

void *GeDeviceResManager::GetStream(size_t stream_id) const { return nullptr; }

bool GeDeviceResManager::SyncStream(size_t stream_id) const { return true; }

bool GeDeviceResManager::SyncAllStreams() const { return true; }
}  // namespace ascend
}  // namespace device
}  // namespace mindspore