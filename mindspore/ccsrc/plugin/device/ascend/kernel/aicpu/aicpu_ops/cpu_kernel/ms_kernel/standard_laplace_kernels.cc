/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021. All rights reserved.
 * Description:
 */
#include "random/standard_laplace.h"
#include "random/standard_laplace_kernels.h"
#include "random/utils.h"

#include <cfloat>
#include <random>
#include <stdlib.h>
#include <memory.h>

#include "aicpu_sharder.h"
#include "common/kernel_errcode.h"
#include "common/kernel_log.h"
#include "cpu_node_def.pb.h"
#include "cpu_attr.pb.h"
#include "ms_types.h"

namespace aicpu {
    uint32_t StandardLaplaceKernel::DoCompute()
    {
        float *tmp_out;
        if (out_count_ > 0) {
            tmp_out = (float *)malloc(out_count_ * sizeof(float));
            if (tmp_out == NULL) {
                return AICPU_KERNEL_STATE_FAILED;
            }
        } else {
            return AICPU_KERNEL_STATE_FAILED;
        }

        uint64_t RNG_seed = GetRNG(seed_, seed2_);
        std::mt19937 gen(RNG_seed);
        std::exponential_distribution<float> expo;
        std::uniform_real_distribution<float> uni;
        for (uint64_t i = 0; i < out_count_; ++i) {
            float expo_random = expo(gen);
            float uni_random = uni(gen);
            // Laplace probability is 0.5.
            if (uni_random < 0.5)
                expo_random = -expo_random;
            tmp_out[i] = expo_random;
        }

        int ret = memcpy_s(reinterpret_cast<void *>(ioAddrs_[kInputOutput3]), out_count_ * sizeof(float), tmp_out,
                           out_count_ * sizeof(float));
        free(tmp_out);
        tmp_out = NULL;
        if (ret < 0) {
            return AICPU_KERNEL_STATE_FAILED;
        }
        return AICPU_KERNEL_STATE_SUCCESS;
    }

    uint32_t StandardLaplaceKernel::ParseKernelParam()
    {
        ::google::protobuf::Map<::std::string, ::aicpuops::AttrValue> nodedef_map = nodeDef_.attrs();
        // seed
        seed_ = reinterpret_cast<int64_t *>(ioAddrs_[1]);
        seed2_ = reinterpret_cast<int64_t *>(ioAddrs_[kInputOutput2]);

        // get inputs
        // shape of one batch
        uint64_t tmp_count = 1;
        aicpuops::Tensor shape_tensor = nodeDef_.inputs(0);
        aicpuops::TensorShape input_shape = shape_tensor.tensor_shape();
        MsDataType shape_dt = static_cast<MsDataType>(shape_tensor.tensor_type());
        for (int i = 0; i < input_shape.dim_size(); ++i) {
            tmp_count *= input_shape.dim(i).size();
        }
        if (shape_dt == MS_INT32) {
            auto input0 = reinterpret_cast<int32_t *>(ioAddrs_[0]);
            for (uint64_t index = 0; index < tmp_count; index++) {
                out_count_ *= input0[index];
            }
        } else {
            auto input0 = reinterpret_cast<int64_t *>(ioAddrs_[0]);
            for (uint64_t index = 0; index < tmp_count; index++) {
                out_count_ *= input0[index];
            }
        }

        return AICPU_KERNEL_STATE_SUCCESS;
    }
} // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t StandardLaplace(void *param)
{
    aicpu::StandardLaplaceKernel standardlaplaceKernel;
    return standardlaplaceKernel.Compute(param);
}
}
