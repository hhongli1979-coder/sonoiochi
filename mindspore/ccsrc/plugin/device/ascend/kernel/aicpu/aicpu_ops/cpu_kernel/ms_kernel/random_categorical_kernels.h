#ifndef _AICPU_RAMDOM_CATEGORICAL_KERNELS_H_
#define _AICPU_RANDOM_CATEGORICAL_KERNELS_H_

#include "common/kernel_base.h"
#include "ms_types.h"

namespace aicpu {
class RandomCategoricalKernel : public KernelBase {
public:
    explicit RandomCategoricalKernel() : KernelBase("RandomCategorical") {}

    ~RandomCategoricalKernel() = default;

    int64_t batch_size_;
    int num_classes_;
    MsDataType input_type_;
    MsDataType output_type_;


protected:
    uint32_t DoCompute() override;
    template <typename T> uint32_t DoComputeWithOutputType(T input_type);
    template <typename T, typename S> uint32_t DoComputeForEachType(T input_type, S output_type);
    uint32_t ParseKernelParam() override;
};
}
#endif
