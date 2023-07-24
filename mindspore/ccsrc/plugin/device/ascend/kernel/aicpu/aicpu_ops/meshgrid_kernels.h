#ifndef _AICPU_MESHGRID_KERNELS_H_
#define _AICPU_MESHGRID_KERNELS_H_

#include "kernel_base.h"
#include "Eigen/Core"
#include "unsupported/Eigen/CXX11/Tensor"

namespace aicpu {
class MeshgridKernel : public KernelBase {
 public:
  explicit MeshgridKernel() : KernelBase("Meshgrid") {}
  ~MeshgridKernel() = default;

  aicpuops::DataType input_type_;
  std::string indexing_;
  size_t ndim_ = 0;
  std::vector<int> bcast_;

 protected:
  uint32_t DoCompute() override;
  uint32_t ParseKernelParam() override;
};
}  // namespace aicpu
#endif
