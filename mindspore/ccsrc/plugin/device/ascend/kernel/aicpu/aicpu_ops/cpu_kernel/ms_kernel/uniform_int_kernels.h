#ifndef _AICPU_UNIFORM_INT_KERNELS_H_
#define _AICPU_UNIFORM_INT_KERNELS_H_

#include "kernel_base.h"

namespace aicpu {
class UniformIntKernel : public KernelBase {
public:
    explicit UniformIntKernel() : KernelBase("UniformInt") {}

    ~UniformIntKernel() = default;

protected:
    uint32_t DoCompute() override;

    uint32_t ParseKernelParam() override;

    int32_t a_ = 0;
    int32_t b_ = 0;
    int64_t *seed_ = NULL;
    int64_t *seed2_ = NULL;
    uint64_t out_count_ = 1;
};
} // namespace aicpu
#endif
