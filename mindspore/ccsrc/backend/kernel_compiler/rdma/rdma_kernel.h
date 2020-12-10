#ifndef MINDSPORE_RDMA_KERNEL_H
#define MINDSPORE_RDMA_KERNEL_H
#include <string>
#include <vector>
#include <algorithm>
#include "common/opskernel/ge_task_info.h"
#include "hccl/base.h"
#include "hccl/hcom.h"
#include "backend/kernel_compiler/ascend_kernel_mod.h"
using HcomRemoteAccessAddrInfo = ge::HcomRemoteAccessAddrInfo;
namespace mindspore {
namespace kernel {
struct SharedMemInfo {
  string op_name;
  string shm_name;
  uint64_t mem_size = 0;
  int fd = 0;
  void * device_address;
  void * host_address;
  SharedMemInfo() = default;
  SharedMemInfo(string name, uint64_t size) : op_name(std::move(name)), mem_size(size) {}
};

class RdmaKernel : public AscendKernelMod {
 public:
  RdmaKernel() = default;
  ~RdmaKernel() override = default;
  const std::vector<size_t> &GetInputSizeList() const override;
  const std::vector<size_t> &GetOutputSizeList() const override;
  const std::vector<size_t> &GetWorkspaceSizeList() const override;
  bool HostAllocate(SharedMemInfo &mem_info);
  bool HostDeAllocate(SharedMemInfo &mem_info);
  bool RemoteRead(std::vector<HcomRemoteAccessAddrInfo> &addrInfos);
  bool RemoteWrite();
  bool RemoteMemRegister(MemRegisterAddr (&MemRegAddr)[4], int size);
  virtual bool Init(const AnfNodePtr &anf_node);
  std::vector<TaskInfoPtr> GenTask(const std::vector<AddressPtr> &, const std::vector<AddressPtr> &,
                                   const std::vector<AddressPtr> &, uint32_t) override;
 protected:
  AnfNodePtr anf_node_;
  std::vector<size_t> input_size_list_;
  std::vector<size_t> output_size_list_;
  std::vector<size_t> workspace_size_list_;
 private:
  std::mutex rdma_mutex_;
  std::condition_variable cond_;
};

class HcomExecutorManager {
 public:
  static HcomExecutorManager &GetInstance() {
    static HcomExecutorManager instance;
    return instance;
  }

  bool Initialize();
  bool Finalize();
  void *handle() { return handle_; }

 private:
  HcomExecutorManager() = default;
  ~HcomExecutorManager() = default;
  DISABLE_COPY_AND_ASSIGN(HcomExecutorManager);

  void *handle_{nullptr};
  bool initialized_{false};
};

using RdmaKernelCreater = std::function<std::shared_ptr<RdmaKernel>()>;

class RdmaKernelFactory {
  RdmaKernelFactory() = default;
  ~RdmaKernelFactory() = default;

 public:
  static RdmaKernelFactory &Get();
  void Registe(const string &name, RdmaKernelCreater &&fun);
  static std::shared_ptr<RdmaKernel> Get(const string &name);

 private:
  std::map<string, RdmaKernelCreater> RdmaKernelMap_;
};

class _RdmaKernelRegister {
 public:
  _RdmaKernelRegister(const string &name, RdmaKernelCreater &&fun) {
    RdmaKernelFactory::Get().Registe(name, std::move(fun));
  }
  ~_RdmaKernelRegister() = default;
};

#define _MS_RDMA_REG_KERNEL_REG(KNAME, clazz)                                              \
  static_assert(std::is_base_of<RdmaKernel, clazz>::value, " must be base of RdmaKernel"); \
  static const _RdmaKernelRegister g_##KNAME##_##_kernel_reg(#KNAME, []() {                \
    std::shared_ptr<clazz> ptr = nullptr;                                                  \
    ptr = std::make_shared<clazz>();                                                       \
    MS_EXCEPTION_IF_NULL(ptr);                                                             \
    return ptr;                                                                            \
  });

#define MS_RDMA_REG_KERNEL(KNAME, clazz) _MS_RDMA_REG_KERNEL_REG(KNAME, clazz)
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_RDMA_KERNEL_H
