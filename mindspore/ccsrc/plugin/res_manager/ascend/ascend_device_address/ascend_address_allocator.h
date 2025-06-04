#ifndef MINDSPORE_ASCEND_ADDRESS_ALLOCATOR_H
#define MINDSPORE_ASCEND_ADDRESS_ALLOCATOR_H

#include "ops/kernel/include/common/device_address.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_memory_manager.h"
#include "plugin/res_manager/ascend/mem_manager/ascend_memory_pool.h"
#include <memory>
#include <vector>

namespace mindspore {
namespace device {
namespace ascend {

class AscendAddressAllocator : public AddressAllocator {
 public:
  explicit AscendAddressAllocator(std::shared_ptr<AscendMemoryManager> mem_manager);
  
  void *Alloc(size_t size, uint32_t stream_id) override;
  bool Free(void *address_ptr) override;
  
  // 扩展的Ascend专用接口
  void *AllocStaticMemory(size_t size, uint32_t stream_id);
  std::vector<void *> AllocContinuousMemory(const std::vector<size_t> &size_list, uint32_t stream_id);
  void FreePartMemorys(const std::vector<void *> &free_addrs,
                      const std::vector<void *> &keep_addrs,
                      const std::vector<size_t> &keep_addr_sizes);
  void DefragMemory();

 private:
  std::shared_ptr<AscendMemoryManager> mem_manager_;
};

class AscendDeviceAddress : public DeviceAddress {
 public:
  // 继承基类构造函数
  using DeviceAddress::DeviceAddress;
  
  // Ascend设备地址特有方法
  void SetAllocator(std::shared_ptr<AscendMemoryManager> mem_manager);
  void *GetValidPtr(size_t size);

 private:
  std::shared_ptr<AscendMemoryManager> mem_manager_{nullptr};
};

}  // namespace ascend
}  // namespace device
}  // namespace mindspore

#endif // MINDSPORE_ASCEND_ADDRESS_ALLOCATOR_H
