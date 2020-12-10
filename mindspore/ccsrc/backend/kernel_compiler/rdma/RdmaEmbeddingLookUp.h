#ifndef MINDSPORE_RDMAEMBEDDINGLOOKUP_H
#define MINDSPORE_RDMAEMBEDDINGLOOKUP_H

#include <vector>
#include <memory>
#include "backend/kernel_compiler/rdma/rdma_kernel.h"
namespace mindspore {
namespace kernel {
class RdmaEmbeddingLookUpKernel : public RdmaKernel {
 public:
  RdmaEmbeddingLookUpKernel() = default;
  ~RdmaEmbeddingLookUpKernel() override = default;
  bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> & /*workspace*/,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override;
  bool Init(const AnfNodePtr &anf_node) override;

 private:
  SharedMemInfo mem_info_;
  //  DeviceMemPtr DeviceAddr_;
  uint64_t table_size_;
  uint64_t byte_;
  uint64_t indice_size_;
  uint32_t rankId_;
  std::vector<HcomRemoteAccessAddrInfo> addrInfos_;
};

MS_RDMA_REG_KERNEL(RdmaEmbeddingLookup, RdmaEmbeddingLookUpKernel);
}
}
#endif  // MINDSPORE_RDMAEMBEDDINGLOOKUP_H
