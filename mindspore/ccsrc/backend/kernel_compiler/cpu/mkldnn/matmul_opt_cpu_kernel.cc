/**
 * Copyright 2019 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#if 0
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <utility>
#include "utils/ms_utils.h"
#include "runtime/device/cpu/cpu_device_address.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_kernel_engine.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_thread_pool.h"
#include "backend/kernel_compiler/cpu/mkldnn/mkl_eigen_thread_pool.h"
#include "backend/kernel_compiler/cpu/mkldnn/matmul_opt_cpu_kernel.h"

namespace mindspore {
namespace kernel {
namespace {

void init_vector(std::vector<float> &v) {
    std::mt19937 gen;
    std::uniform_real_distribution<float> u(-1, 1);

    for (auto &e : v)
        e = u(gen);
}

int compare_vectors(const std::vector<float> &v1, const std::vector<float> &v2,
        int64_t K, const char *message) {
    double v1_l2 = 0, diff_l2 = 0;
    for (size_t n = 0; n < v1.size(); ++n) {
        float diff = v1[n] - v2[n];
        v1_l2 += v1[n] * v1[n];
        diff_l2 += diff * diff;
    }

    v1_l2 = std::sqrt(v1_l2);
    diff_l2 = std::sqrt(diff_l2);

    // Finding the reasonable (tight and accurate) threshold is quite difficult
    // problem.
    // The implementation testing might also use special data filling to
    // alleviate issues related to the finite precision arithmetic.
    // However, in simple cases the machine epsilon multiplied by log(K) should
    // work reasonably well.
    const double threshold = std::numeric_limits<float>::epsilon()
            * std::log(std::max(2., (double)K));
    bool ok = diff_l2 <= threshold * v1_l2;

    printf("%s\n\tL2 Norms"
           "\n\t\tReference matrix:%g\n\t\tError:%g\n\t\tRelative_error:%g\n"
           "\tAccuracy check: %s\n",
            message, v1_l2, diff_l2, diff_l2 / v1_l2, ok ? "OK" : "FAILED");

    return ok ? 0 : 1;
}

} // namespace

int number_of_runs = 1;
float fixed_beta = 0.f;

dnnl::engine eng(dnnl::engine::kind::cpu, 0); // We create a global engine for simplicity

// Create a _dynamic_ MatMul primitive that can work with arbitrary shapes
// and alpha parameters.
// Warning: current limitation is that beta parameter should be known in
// advance (use fixed_beta).
dnnl::matmul dynamic_matmul_create() {
    // We assume that beta is known at the primitive creation time
    float beta = fixed_beta;

    dnnl::memory::dims a_shape = {DNNL_RUNTIME_DIM_VAL, DNNL_RUNTIME_DIM_VAL};
    dnnl::memory::dims b_shape = {DNNL_RUNTIME_DIM_VAL, DNNL_RUNTIME_DIM_VAL};
    dnnl::memory::dims c_shape = {DNNL_RUNTIME_DIM_VAL, DNNL_RUNTIME_DIM_VAL};

    dnnl::memory::dims a_strides = {DNNL_RUNTIME_DIM_VAL, DNNL_RUNTIME_DIM_VAL};
    dnnl::memory::dims b_strides = {DNNL_RUNTIME_DIM_VAL, DNNL_RUNTIME_DIM_VAL};
    dnnl::memory::dims c_strides = {DNNL_RUNTIME_DIM_VAL, 1};

    dnnl::memory::desc a_md(a_shape, dnnl::memory::data_type::f32, a_strides);
    dnnl::memory::desc b_md(b_shape, dnnl::memory::data_type::f32, b_strides);
    dnnl::memory::desc c_md(c_shape, dnnl::memory::data_type::f32, c_strides);

    // Create attributes (to handle alpha dynamically and beta if necessary)
    dnnl::primitive_attr attr;
    attr.set_output_scales(/* mask */ 0, {DNNL_RUNTIME_F32_VAL});
    if (beta != 0.f) {
        dnnl::post_ops po;
        po.append_sum(beta);
        attr.set_post_ops(po);
    }

    // Create a MatMul primitive
    dnnl::matmul::desc matmul_d(a_md, b_md, c_md);
    dnnl::matmul::primitive_desc matmul_pd(matmul_d, attr, eng);
    return dnnl::matmul(matmul_pd);
}

// Execute a _dynamic_ MatMul primitive created earlier. All the parameters are
// passed at a run-time (except for beta which has to be specified at the
// primitive creation time due to the current limitation).
void dynamic_matmul_execute(dnnl::matmul &matmul_p, char transA, char transB,
        int64_t M, int64_t N, int64_t K, float alpha, const float *A,
        int64_t lda, const float *B, int64_t ldb, float beta, float *C,
        int64_t ldc) {
    using dims = dnnl::memory::dims;

    if (beta != fixed_beta)
        throw std::logic_error("Run-time beta is not yet supported.");

    // Translate transA and transB
    dims a_strides = tolower(transA) == 'n' ? dims {lda, 1} : dims {1, lda};
    dims b_strides = tolower(transB) == 'n' ? dims {ldb, 1} : dims {1, ldb};

    // Wrap raw pointers into oneDNN memories (with proper shapes)
    dnnl::memory A_m({{M, K}, dnnl::memory::data_type::f32, a_strides}, eng, (void *)A);
    dnnl::memory B_m({{K, N}, dnnl::memory::data_type::f32, b_strides}, eng, (void *)B);
    dnnl::memory C_m({{M, N}, dnnl::memory::data_type::f32, {ldc, 1}}, eng, (void *)C);

    // Prepare oneDNN memory for alpha
    dnnl::memory alpha_m({{1}, dnnl::memory::data_type::f32, {1}}, eng, &alpha);

    // Execute the MatMul primitive
    dnnl::stream s(eng);
    matmul_p.execute(s,
            {{DNNL_ARG_SRC, A_m}, {DNNL_ARG_WEIGHTS, B_m}, {DNNL_ARG_DST, C_m},
                    {DNNL_ARG_ATTR_OUTPUT_SCALES, alpha_m}});
    s.wait();
}

// Create and execute a _static_ MatMul primitive. All shapes and parameters
// are hard-coded in the primitive and cannot be changed later.
void static_matmul_create_and_execute(char transA, char transB, int64_t M,
        int64_t N, int64_t K, float alpha, const float *A, int64_t lda,
        const float *B, int64_t ldb, float beta, float *C, int64_t ldc) {
    using dims = dnnl::memory::dims;

    // Prepare strides based on the transA and transB flags: transposed
    // matrices have strides swapped
    dims a_strides = tolower(transA) == 'n' ? dims {lda, 1} : dims {1, lda};
    dims b_strides = tolower(transB) == 'n' ? dims {ldb, 1} : dims {1, ldb};

    // Prepare memory descriptors
    dnnl::memory::desc a_md({M, K}, dnnl::memory::data_type::f32, a_strides);
    dnnl::memory::desc b_md({K, N}, dnnl::memory::data_type::f32, b_strides);
    dnnl::memory::desc c_md({M, N}, dnnl::memory::data_type::f32, {ldc, 1});

    // Create attributes (to handle alpha and beta if necessary)
    dnnl::primitive_attr attr;
    if (alpha != 1.f) attr.set_output_scales(/* mask */ 0, {alpha});
    if (beta != 0.f) {
        dnnl::post_ops po;
        po.append_sum(beta);
        attr.set_post_ops(po);
    }

    // Create a MatMul primitive
    dnnl::matmul::desc matmul_d(a_md, b_md, c_md);
    dnnl::matmul::primitive_desc matmul_pd(matmul_d, attr, eng);
    dnnl::matmul matmul_p(matmul_pd);

    // Wrap raw pointers into oneDNN memory objects
    dnnl::memory A_m(a_md, eng, (void *)A);
    dnnl::memory B_m(b_md, eng, (void *)B);
    dnnl::memory C_m(c_md, eng, (void *)C);

    // Execute the MatMul primitive.
    // Since here all shapes and parameters are static, please note that we
    // don't need to pass alpha (scales) again, as they are already hard-coded
    // in the primitive descriptor. Also, we are not allowed to change the
    // shapes of matrices A, B, and C -- they should exactly match
    // the memory descriptors passed to MatMul operation descriptor.
    dnnl::stream s(eng);
    matmul_p.execute(s,
            {{DNNL_ARG_SRC, A_m}, {DNNL_ARG_WEIGHTS, B_m},
                    {DNNL_ARG_DST, C_m}});
    s.wait();
}

void sgemm_and_matmul_with_params(char transA, char transB, int64_t M,
        int64_t N, int64_t K, float alpha, float beta) {
    if (beta != fixed_beta)
        throw std::logic_error("Run-time beta is not yet supported.");

    // Allocate and initialize matrices
    std::vector<float> A(M * K);
    init_vector(A);

    std::vector<float> B(K * N);
    init_vector(B);

    std::vector<float> C_sgemm(M * N);
    init_vector(C_sgemm);

    std::vector<float> C_dynamic_matmul = C_sgemm;
    std::vector<float> C_static_matmul = C_sgemm;

    // Prepare leading dimensions
    int64_t lda = tolower(transA) == 'n' ? K : M;
    int64_t ldb = tolower(transB) == 'n' ? N : K;
    int64_t ldc = N;

    std::cout<<std::endl<<"A:"<<std::endl;
    for (size_t i = 0; i < 100; ++i) {
        std::cout<<A[i]<<" ";
    }
    std::cout<<std::endl<<"B:"<<std::endl;
    for (size_t i = 0; i < 100; ++i) {
        std::cout<<B[i]<<" ";
    }
    std::cout<<std::endl<<"C_sgemm:"<<std::endl;
    for (size_t i = 0; i < 100; ++i) {
        std::cout<<C_sgemm[i]<<" ";
    }
    std::cout<<std::endl;

    auto t1=std::chrono::steady_clock::now();
    // 1. Execute sgemm
    for (int run = 0; run < number_of_runs; ++run)
        dnnl_sgemm(transA, transB, M, N, K, alpha, A.data(), lda, B.data(), ldb,
                beta, C_sgemm.data(), ldc);
    auto t2=std::chrono::steady_clock::now();
    std::cout<<"cost time:"<<std::chrono::duration<double,std::micro>(t2-t1).count()<<std::endl;

    t1=std::chrono::steady_clock::now();
    // 2.a Create dynamic MatMul
    auto dynamic_matmul = dynamic_matmul_create();
    // 2.b Execute
    for (int run = 0; run < number_of_runs; ++run)
        dynamic_matmul_execute(dynamic_matmul, transA, transB, M, N, K, alpha,
                A.data(), lda, B.data(), ldb, beta, C_dynamic_matmul.data(),
                ldc);
    t2=std::chrono::steady_clock::now();
    std::cout<<"cost time:"<<std::chrono::duration<double,std::micro>(t2-t1).count()<<std::endl;

    // 3. Execute static MatMul
    t1=std::chrono::steady_clock::now();
    for (int run = 0; run < number_of_runs; ++run)
        static_matmul_create_and_execute(transA, transB, M, N, K, alpha,
                A.data(), lda, B.data(), ldb, beta, C_static_matmul.data(),
                ldc);
    t2=std::chrono::steady_clock::now();
    std::cout<<"cost time:"<<std::chrono::duration<double,std::micro>(t2-t1).count()<<std::endl;

    int rc = 0;
    rc |= compare_vectors(
            C_sgemm, C_dynamic_matmul, K, "Compare SGEMM vs dynamic MatMul");
    if (rc) throw std::logic_error("The resulting matrices diverged too much.");
    rc |= compare_vectors(
            C_sgemm, C_static_matmul, K, "Compare SGEMM vs static MatMul");
    if (rc) throw std::logic_error("The resulting matrices diverged too much.");
}



void MatMulCPUKernel::InitKernel(const CNodePtr &kernel_node) {
  MS_EXCEPTION_IF_NULL(kernel_node);
  std::vector<size_t> src_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 0);
  std::vector<size_t> weight_shape = AnfAlgo::GetInputDeviceShape(kernel_node, 1);
  std::vector<size_t> dst_shape = AnfAlgo::GetOutputDeviceShape(kernel_node, 0);

  if (src_shape.size() != 2 || weight_shape.size() != 2 || dst_shape.size() != 2) {
    MS_LOG(EXCEPTION) << "matmul invalid input size";
  }
  bool trans_a = AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_A);
  bool trans_b = AnfAlgo::GetNodeAttr<bool>(kernel_node, TRANSPOSE_B);
  if (trans_a) {
    trans_a_ = TRANSPOSE_YES;
    dim_m_ = static_cast<dnnl_dim_t>(src_shape[1]);
    dim_k_ = static_cast<dnnl_dim_t>(src_shape[0]);
  } else {
    dim_m_ = static_cast<dnnl_dim_t>(src_shape[0]);
    dim_k_ = static_cast<dnnl_dim_t>(src_shape[1]);
  }
  if (trans_b) {
    trans_b_ = TRANSPOSE_YES;
  }
  dim_n_ = static_cast<dnnl_dim_t>(dst_shape[1]);
}

bool MatMulCPUKernel::Launch(const std::vector<kernel::AddressPtr> &inputs,
                             const std::vector<kernel::AddressPtr> & /*workspace*/,
                             const std::vector<kernel::AddressPtr> &outputs) {
  if (inputs.size() < 2 || outputs.empty()) {
    MS_LOG(EXCEPTION) << "matmul error input output size!";
  }
  dnnl_dim_t lda = dim_m_;
  if (trans_a_ == TRANSPOSE_NO) {
    lda = dim_k_;
  }
  dnnl_dim_t ldb = dim_k_;
  if (trans_b_ == TRANSPOSE_NO) {
    ldb = dim_n_;
  }
  auto input_a = reinterpret_cast<float *>(inputs[0]->addr);
  auto input_b = reinterpret_cast<float *>(inputs[1]->addr);
  auto output = reinterpret_cast<float *>(outputs[0]->addr);

  auto tp = MklDnnThreadPoolWrapper::GetInstance().CreateThreadPoolPtr();
  // std::cout<< "*************************************************"<<std::flush<<std::endl;
  // std::cout<< "thread nums:" << tp->get_num_threads()<<std::flush<<std::endl;
  // std::cout<< "*************************************************"<<std::flush<<std::endl;
  auto t1=std::chrono::steady_clock::now();
  (void)dnnl_sgemm_tp(trans_a_, trans_b_, dim_m_, dim_n_, dim_k_, 1.f, input_a, lda, input_b, ldb, 0.f, output, dim_n_, tp);
  auto t2=std::chrono::steady_clock::now();
  std::cout<< "MatMulCPUKernel dnnl_sgemm_tp cost time:"<<std::chrono::duration<double,std::micro>(t2-t1).count()<<std::flush<<std::endl;
  
  t1=std::chrono::steady_clock::now();
  (void)dnnl_sgemm(trans_a_, trans_b_, dim_m_, dim_n_, dim_k_, 1.f, input_a, lda, input_b, ldb, 0.f, output, dim_n_);
  t2=std::chrono::steady_clock::now();
  std::cout<< "MatMulCPUKernel dnnl_sgemm cost time:"<<std::chrono::duration<double,std::micro>(t2-t1).count()<<std::flush<<std::endl;

  t1=std::chrono::steady_clock::now();
  auto dynamic_matmul = dynamic_matmul_create();
  (void)dynamic_matmul_execute(dynamic_matmul, trans_a_, trans_b_, dim_m_, dim_n_, dim_k_, 1.f, input_a, lda, input_b, ldb, 0.f, output, dim_n_);
  t2=std::chrono::steady_clock::now();
  std::cout<< "MatMulCPUKernel dynamic_matmul_execute cost time:"<<std::chrono::duration<double,std::micro>(t2-t1).count()<<std::flush<<std::endl;

  t1=std::chrono::steady_clock::now();
  (void)static_matmul_create_and_execute(trans_a_, trans_b_, dim_m_, dim_n_, dim_k_, 1.f, input_a, lda, input_b, ldb, 0.f, output, dim_n_);
  t2=std::chrono::steady_clock::now();
  std::cout<< "MatMulCPUKernel static_matmul_create_and_execute cost time:"<<std::chrono::duration<double,std::micro>(t2-t1).count()<<std::flush<<std::endl;


  return true;
}

}  // namespace kernel
}  // namespace mindspore

#endif