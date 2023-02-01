#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_SPARSE_BATCH_MATMUL_GPU_KERNEL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_SPARSE_BATCH_MATMUL_GPU_KERNEL_H_

// #include <cublas_v2.h>
// #include <cuda_runtime_api.h>
#include <vector>
#include <string>
#include "plugin/device/gpu/kernel/gpu_kernel.h"
#include "plugin/device/gpu/kernel/gpu_kernel_factory.h"
#include "plugin/device/gpu/kernel/kernel_constants.h"
#include "plugin/device/gpu/kernel/cuda_impl/cuda_ops/fill_impl.cuh"
#include "include/common/utils/convert_utils.h"

// #include "backend/kernel_compiler/gpu/cuda_impl/tensor_add_3_zyy_impl.cuh"

namespace mindspore {
namespace kernel {
template <typename T>
class SparseBatchMatMulGpuKernelMod : public DeprecatedNativeGpuKernelMod{
    public:
    SparseBatchMatMulGpuKernelMod() {};
    ~SparseBatchMatMulGpuKernelMod() = default;

    bool Launch(const std::vector<AddressPtr> &inputs, const std::vector<AddressPtr> &workspace,
              const std::vector<AddressPtr> &outputs, void *stream_ptr) override {
            return true;
    }

    bool Init(const CNodePtr &kernel_node) override{
        kernel_name_ = common::AnfAlgo::GetCNodeName(kernel_node);
        kernel_node_ = kernel_node;
        return true;
    }

    protected:
    void InitSizeLists() override {
        return;
    }
};

}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_GPU_MATH_SPARSE_BATCH_MATMUL_KERNEL_H_