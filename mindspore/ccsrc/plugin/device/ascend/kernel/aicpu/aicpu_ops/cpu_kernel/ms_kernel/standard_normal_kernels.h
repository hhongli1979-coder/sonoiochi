#ifndef _AICPU_NORMAL_KERNELS_H_
#define _AICPU_NORMAL_KERNELS_H_

#include "kernel_base.h"

namespace aicpu {
class StandardNormalKernel : public KernelBase {
public:
    explicit StandardNormalKernel() : KernelBase("StandardNormal") {}

    ~StandardNormalKernel() = default;

protected:
    uint32_t DoCompute() override;

    uint32_t ParseKernelParam() override;

    int64_t *seed_ = NULL;
    int64_t *seed2_ = NULL;
    uint64_t out_count_ = 1;
};
} // namespace aicpu
#endif
