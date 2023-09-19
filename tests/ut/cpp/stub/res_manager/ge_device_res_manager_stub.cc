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

void GeDeviceResManager::FreeMemory(void *ptr) const { return; }
}  // namespace ascend
}  // namespace device
}  // namespace mindspore