#ifndef _AICPU_LAPLACE_KERNELS_H_
#define _AICPU_LAPLACE_KERNELS_H_

#include "kernel_base.h"

namespace aicpu {
class StandardLaplaceKernel : public KernelBase {
public:
    explicit StandardLaplaceKernel() : KernelBase("StandardLaplace") {}

    ~StandardLaplaceKernel() = default;

protected:
    uint32_t DoCompute() override;

    uint32_t ParseKernelParam() override;

    int64_t *seed_ = NULL;
    int64_t *seed2_ = NULL;
    uint64_t out_count_ = 1;
};
} // namespace aicpu
#endif
