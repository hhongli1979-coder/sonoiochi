#include "plugin/res_manager/ascend/ascend_device_address/ascend_device_address.h"
#include "plugin/res_manager/ascend/hal_manager/ascend_hal_manager.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace device {
namespace ascend {

class AscendAddressAllocator : public AddressAllocator {
 public:
  explicit AscendAddressAllocator(std::shared_ptr<AscendMemoryManager> mem_manager) 
      : mem_manager_(mem_manager) {
    MS_EXCEPTION_IF_NULL(mem_manager_);
  }

  void *Alloc(size_t size, uint32_t stream_id) override {
    MS_EXCEPTION_IF_NULL(mem_manager_);
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    
    AscendHalManager::GetInstance().SetContext(device_id);
    return mem_manager_->MallocMemFromMemPool(size, false, false, stream_id);
  }

  bool Free(void *address_ptr) override {
    MS_EXCEPTION_IF_NULL(mem_manager_);
    MS_EXCEPTION_IF_NULL(address_ptr);
    mem_manager_->FreeMemFromMemPool(address_ptr);
    return true;
  }

  void *AllocStaticMemory(size_t size, uint32_t stream_id) override {
    MS_EXCEPTION_IF_NULL(mem_manager_);
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    
    AscendHalManager::GetInstance().SetContext(device_id);
    return mem_manager_->MallocMemFromMemPool(size, true, false, stream_id);
  }

  std::vector<void *> AllocContinuousMemory(const std::vector<size_t> &size_list, uint32_t stream_id) override {
    MS_EXCEPTION_IF_NULL(mem_manager_);
    auto ms_context = MsContext::GetInstance();
    MS_EXCEPTION_IF_NULL(ms_context);
    auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    
    AscendHalManager::GetInstance().SetContext(device_id);
    return mem_manager_->MallocContinuousMemFromMemPool(size_list, stream_id);
  }

  void FreePartMemorys(const std::vector<void *> &free_addrs,
                      const std::vector<void *> &keep_addrs,
                      const std::vector<size_t> &keep_addr_sizes) override {
    AscendMemoryPool::GetInstance().FreePartTensorMems(free_addrs, keep_addrs, keep_addr_sizes);
  }

  void DefragMemory() override {
    AscendMemoryPool::GetInstance().DefragMemory();
  }

 private:
  std::shared_ptr<AscendMemoryManager> mem_manager_;
};

AscendDeviceAddress::AscendDeviceAddress(void *ptr, size_t size, const std::string &format, TypeId type_id,
                                       const std::string &device_name, uint32_t device_id)
    : DeviceAddress(ptr, size, format, type_id, device_name, device_id) {}

AscendDeviceAddress::AscendDeviceAddress(void *ptr, size_t size, const ShapeVector &shape_vector, const Format &format,
                                       TypeId type_id, const std::string &device_name, uint32_t device_id,
                                       uint32_t stream_id)
    : DeviceAddress(ptr, size, shape_vector, format, type_id, device_name, device_id, stream_id) {}

void AscendDeviceAddress::SetAllocator(std::shared_ptr<AscendMemoryManager> mem_manager) {
  mem_manager_ = mem_manager;
  if (mem_manager_ != nullptr) {
    auto allocator = std::make_shared<AscendAddressAllocator>(mem_manager_);
    set_allocator(allocator);
  }
}

void *AscendDeviceAddress::GetValidPtr(size_t size) {
  if (GetPtr() == nullptr) {
    auto allocator = this->allocator();
    if (allocator != nullptr) {
      void *ptr = allocator->Alloc(size, stream_id());
      if (ptr != nullptr) {
        set_ptr(ptr);
        set_from_mem_pool(true);
      }
      return ptr;
    }
  }
  return GetPtr();
}


}  // namespace ascend
}  // namespace device
}  // namespace mindspore