#include <cfloat>
#include <ctime>
#include <random>
#include <memory.h>
#include <time.h>

#include "Eigen/Core"
#include "unsupported/Eigen/CXX11/Tensor"
#include "aicpu_sharder.h"
#include "common/kernel_errcode.h"
#include "common/kernel_log.h"
#include "random_categorical.h"
#include "random_categorical_kernels.h"
#include "cpu_node_def.pb.h"
#include "cpu_attr.pb.h"


namespace aicpu {
uint32_t RandomCategoricalKernel::DoCompute()
{
    switch (input_type_) {
        case MS_FLOAT32: {
            float input_type = 0;
            DoComputeWithOutputType(input_type);
            break;
        }
        case MS_FLOAT16: {
            // Eigen::half input_type = Eigen::half(0);
            float input_type = 0;
            DoComputeWithOutputType(input_type);
            break;
        }
        case MS_FLOAT64: {
            double input_type = 0;
            DoComputeWithOutputType(input_type);
            break;
        }
        default: {
            AICPU_LOGE("RandomCategorical op don't support input tensor types");
            return AICPU_KERNEL_STATE_FAILED;
        }
    }
    return AICPU_KERNEL_STATE_SUCCESS;
}

template <typename T> uint32_t RandomCategoricalKernel::DoComputeWithOutputType(T input_type)
{
    switch (output_type_) {
        case MS_INT16: {
            int16_t output_type = 0;
            RandomCategoricalKernel::DoComputeForEachType(input_type, output_type);
            break;
        }
        case MS_INT32: {
            int output_type = 0;
            RandomCategoricalKernel::DoComputeForEachType(input_type, output_type);
            break;
        }
        case MS_INT64: {
            int64_t output_type = 0;
            RandomCategoricalKernel::DoComputeForEachType(input_type, output_type);
            break;
        }
        default: {
            AICPU_LOGE("RandomCategorical op don't support output tensor types");
            return AICPU_KERNEL_STATE_FAILED;
        }
    }
    return AICPU_KERNEL_STATE_SUCCESS;
}

template <typename T, typename S> uint32_t RandomCategoricalKernel::DoComputeForEachType(T input_type, S output_type)
{
    clock_t start, end;
    start = clock();

    // start categorical
    // aux params
    int64_t batch_size = batch_size_;
    int num_classes = num_classes_;
    // input
    Eigen::TensorMap<Eigen::Tensor<T, 2, Eigen::RowMajor>> input_map((T *)ioAddrs_[0], batch_size, num_classes);
    const auto &logits = Eigen::Tensor<T, 2, Eigen::RowMajor>(input_map);
    int num_samples = *reinterpret_cast<int *>(ioAddrs_[1]);
    int seed = *reinterpret_cast<int *>(ioAddrs_[2]);
    // output
    Eigen::TensorMap<Eigen::Tensor<S, 2, Eigen::RowMajor>> output((S *)ioAddrs_[3], batch_size, num_samples);

    // compute
    int64_t limit_row = batch_size;
    int64_t start_row = 0;
    Eigen::Tensor<T, 1, Eigen::RowMajor> cdf(num_classes);
    for (int64_t b = start_row; b < limit_row; ++b) {
        const auto *logits_row = &logits(b, 0);

        T max = std::numeric_limits<T>::lowest();
        for (int64_t j = 0; j < num_classes; ++j) {
            if (Eigen::numext::isfinite(logits_row[j])) {
                max = std::max(max, logits_row[j]);
            }
        }
        const T max_logit = static_cast<T>(max);
        cdf = (logits.chip(b, 0) - max_logit).exp();

        T running_total = 0;
        for (int64_t j = 0; j < num_classes; ++j) {
            if (Eigen::numext::isfinite(logits_row[j])) {
                running_total += cdf(j);
            }
            cdf(j) = running_total;
        }

        const T *cdf_begin = cdf.data();
        const T *cdf_end = cdf.data() + num_classes;

        std::default_random_engine rng(seed);
        std::uniform_real_distribution<> dist(0, 1);

        for (int64_t j = 0; j < num_samples; ++j) {
            const double to_find = dist(rng) * running_total;
            auto found_iter = std::upper_bound(cdf_begin, cdf_end, to_find);
            output(b, j) = static_cast<S>(std::distance(cdf_begin, found_iter));
        }
    }
    // end categorical

    end = clock();
    AICPU_LOGI("=====compute use time %fms=====", (float)(end - start) * 1000 / CLOCKS_PER_SEC);

    return AICPU_KERNEL_STATE_SUCCESS;
}


uint32_t RandomCategoricalKernel::ParseKernelParam()
{
    clock_t start, end;
    start = clock();

    // start random categorical
    aicpuops::Tensor output_tensor = nodeDef_.outputs(0);
    output_type_ = static_cast<MsDataType>(output_tensor.tensor_type());

    aicpuops::Tensor input_tensor = nodeDef_.inputs(0);
    aicpuops::TensorShape input_shape_ = input_tensor.tensor_shape();
    batch_size_ = input_shape_.dim(0).size();
    num_classes_ = input_shape_.dim(1).size();
    input_type_ = static_cast<MsDataType>(input_tensor.tensor_type());
    // end random categorical

    end = clock();
    AICPU_LOGI("=====parse use time %fms=====", (float)(end - start) * 1000 / CLOCKS_PER_SEC);

    return AICPU_KERNEL_STATE_SUCCESS;
}
} // namespace aicpu

extern "C" {
__attribute__((visibility("default"))) uint32_t RandomCategorical(void *param)
{
    aicpu::RandomCategoricalKernel randomCategoricalKernel;
    return randomCategoricalKernel.Compute(param);
}
}
