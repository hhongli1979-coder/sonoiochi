#ifndef _AICPU_UNIFORM_REAL_KERNELS_H_
#define _AICPU_UNIFORM_REAL_KERNELS_H_

#include "kernel_base.h"

namespace aicpu {
class UniformRealKernel : public KernelBase {
public:
    explicit UniformRealKernel() : KernelBase("UniformReal") {}

    ~UniformRealKernel() = default;

protected:
    uint32_t DoCompute() override;

    uint32_t ParseKernelParam() override;

    int64_t *seed_ = NULL;
    int64_t *seed2_ = NULL;
    uint64_t out_count_ = 1;
};
} // namespace aicpu
#endif
