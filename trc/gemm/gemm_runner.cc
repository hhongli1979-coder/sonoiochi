#include <stdlib.h>
#include <time.h>
#include <getopt.h>
#include <iostream>
#include <fstream>
#include <tuple>
#include <filesystem>
#include <map>
#include <type_traits>
#include <float.h>
#include "include/train/train_session.h"
#include "nnacl/fp32_grad/gemm.h"
#include "nnacl/fp32/matmul_fp32.h"
#include "nnacl/fp16_grad/gemm_fp16.h"

/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
template <typename T>
static void transpose(const T *a, T *at, int row, int col, int stride) {
  for (int r = 0; r < row; r++)
    for (int c = 0; c < col; c++) {
      at[c * row + r] = a[r * stride + c];
    }
}

template <typename T>
static void gemm_nn(int M, int N, int K, T alpha, T *mat_a, int lda, T *mat_B, int ldb, T *mat_c, int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (k = 0; k < K; ++k) {
      T a = alpha * mat_a[i * lda + k];
      for (j = 0; j < N; ++j) {
        mat_c[i * ldc + j] += a * mat_B[k * ldb + j];
      }
    }
  }
}

template <typename T>
static void gemm_nt(int M, int N, int K, T alpha, T *mat_a, int lda, T *mat_b, int ldb, T *mat_c, int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      T sum = 0;
      for (k = 0; k < K; ++k) {
        sum += alpha * mat_a[i * lda + k] * mat_b[j * ldb + k];
      }
      mat_c[i * ldc + j] += sum;
    }
  }
}
template <typename T>
static void gemm_tn(int M, int N, int K, T alpha, T *mat_a, int lda, T *mat_b, int ldb, T *mat_c, int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (k = 0; k < K; ++k) {
      T a = alpha * mat_a[k * lda + i];
      for (j = 0; j < N; ++j) {
        mat_c[i * ldc + j] += a * mat_b[k * ldb + j];
      }
    }
  }
}
template <typename T>
static void gemm_tt(int M, int N, int K, T alpha, T *mat_a, int lda, T *mat_b, int ldb, T *mat_c, int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      T sum = 0;
      for (k = 0; k < K; ++k) {
        sum += alpha * mat_a[i + k * lda] * mat_b[k + j * ldb];
      }
      mat_c[i * ldc + j] += sum;
    }
  }
}

// mat_c = alpha*op( mat_a )*op( mat_b ) + beta*C
// M - number of rows of matrix a
// N - number of cols of matrix b
// K - number of cols of matrix a
template <typename T>
void gemm_cpu(int transpose_a, int transpose_b, int M, int N, int K, T alpha, T *mat_a, int lda, T *mat_b, int ldb,
              T beta, T *mat_c, int ldc) {
  // printf("cpu: %d %d %d %d %d %f %d %d %f %d\n",TA, TB, M, N, K, ALPHA, lda, ldb, BETA, ldc);
  if (beta >= 0.f && beta <= 0.f) {
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        mat_c[i * ldc + j] = 0;
      }
    }
  } else if (beta < 1.f || beta > 1.f) {
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        mat_c[i * ldc + j] *= beta;
      }
    }
  }

  int t;

  for (t = 0; t < M; ++t) {
    if (!transpose_a && !transpose_b) {
      gemm_nn<T>(1, N, K, alpha, mat_a + t * lda, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    } else if (transpose_a && !transpose_b) {
      gemm_tn<T>(1, N, K, alpha, mat_a + t, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    } else if (!transpose_a && transpose_b) {
      gemm_nt<T>(1, N, K, alpha, mat_a + t * lda, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    } else {
      gemm_tt<T>(1, N, K, alpha, mat_a + t, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    }
  }
}
template <typename T>
class GemmRunner {
 public:
  bool read_args(int argc, char *argv[]);
  void setup(int m, int n, int k, int ta, int tb, int stride = 0);
  void clean();
  bool run_test(int m, int n, int k, int ta, int tb);
  float run_test_matmul(int m, int n, int k, int ta, int tb);
  bool run_test_span12(int m, int n, int stride);
  bool run_test_span8(int m, int n, int stride);
  int get_max_m() { return m_max; }
  int get_max_n() { return n_max; }
  int get_max_k() { return k_max; }
  void fill_rnd_data(T *src, unsigned int size) {
    for (int i = 0; i < size; i++) src[i] = static_cast<T>((((float)rand() / (float)RAND_MAX) - 0.5) * 10.f);
  };
  unsigned long measure_matmul(int loops);
  void PrintSome(int n);
  bool is_time_test() { return time_test; }

 private:
  void usage();
  float CompareData(T *output_data, T *correct_data, int data_size);
  int m_max = 10;
  int n_max = 10;
  int k_max = 10;
  T alpha = 1.f;
  T beta = 0.f;
  int lda;
  int ldb;
  int ldc;
  T *mat_a = nullptr;
  T *mat_b = nullptr;
  T *mat_c = nullptr;
  T *mat_c_res = nullptr;
  T *workspace = nullptr;
  bool time_test = false;
};

template <typename T>
float GemmRunner<T>::CompareData(T *output_data, T *correct_data, int data_size) {
  float error = 0;

  // relative error
  float diffSum = 0.0f;
  float sum = 0.0f;
  for (int i = 0; i < data_size; i++) {
    sum += std::abs(correct_data[i]);
  }
  for (int i = 0; i < data_size; i++) {
    float diff = std::abs(output_data[i] - correct_data[i]);
    diffSum += diff;
  }

  error = diffSum / sum;
  return error;
}

template <typename T>
void GemmRunner<T>::usage() {
  std::cout << "Usage: GemmRunner -m<max_size> -n <max_size>"
            << "-k <max_size> -a <alpha> -b (beta) -t (time_test)\n";
}

template <typename T>
void GemmRunner<T>::PrintSome(int num) {
  for (int i = 0; i < num; i++) std::cout << mat_a[i] << " ";
  std::cout << "\n";
  for (int i = 0; i < num; i++) std::cout << mat_b[i] << " ";
  std::cout << "\n";
}

template <typename T>
void GemmRunner<T>::setup(int m, int n, int k, int ta, int tb, int stride) {
  ldc = n;
  lda = m;
  if (ta == 0) lda = k;
  ldb = k;
  if (tb == 0) ldb = n;
  int row = m;   // (ta) ? k : m;
  int col = n;   //  (tb) ? k : n;
  int deep = k;  //(tb) ? n : k;
#ifdef ENABLE_ARM32
  const int num = C4NUM;
#else
  const int num = C12NUM;
#endif

  mat_a = (T *)malloc(sizeof(T) * (m + stride) * (k + stride));
  mat_b = (T *)malloc(sizeof(T) * (k + stride) * (n + stride));
  mat_c = (T *)malloc(sizeof(T) * (m + stride) * (n + stride));
  mat_c_res = (T *)malloc(sizeof(T) * (m + stride) * (n + stride));
  int workspace_size = 0;
  if constexpr (std::is_same<T, float16_t>::value) {
    workspace_size = MatSizeTotalFp16(row, col, deep, 0);
  } else {
    workspace_size = MatSizeTotal(row, col, deep, 0);
  }
  workspace = (T *)malloc(workspace_size * sizeof(T));
  fill_rnd_data(mat_a, (m + stride) * (k + stride));
  fill_rnd_data(mat_b, (n + stride) * (k + stride));
  fill_rnd_data(mat_c, (m + stride) * (n + stride));
  memcpy(mat_c_res, mat_c, sizeof(T) * (m + stride) * (n + stride));
}

template <typename T>
void GemmRunner<T>::clean() {
  if (mat_a != nullptr) {
    free(mat_a);
    mat_a = nullptr;
  }
  if (mat_b != nullptr) {
    free(mat_b);
    mat_b = nullptr;
  }
  if (mat_c != nullptr) {
    free(mat_c);
    mat_c = nullptr;
  }
  if (mat_c_res != nullptr) {
    free(mat_c_res);
    mat_c_res = nullptr;
  }
  if (workspace != nullptr) {
    free(workspace);
    workspace = nullptr;
  }
}

template <typename T>
bool GemmRunner<T>::read_args(int argc, char *argv[]) {
  int opt;
  while ((opt = getopt(argc, argv, "m:n:k:a:bt")) != -1) {
    switch (opt) {
      case 'm':
        m_max = atoi(optarg);
        break;
      case 'n':
        n_max = atoi(optarg);
        break;
      case 'k':
        k_max = atoi(optarg);
        break;
      case 'a':
        alpha = atof(optarg);
        break;
      case 'b':
        beta = atof(optarg);
        break;
      case 't':
        time_test = true;
        break;
      case 'h':
      default:
        usage();
        return false;
    }
  }
  return true;
}

template <typename T>
float GemmRunner<T>::run_test_matmul(int m, int n, int k, int ta, int tb) {
  float res = 0;
  float max_res = 0;
  for (int oa = 0; oa < 2; oa++)
    for (int ob = 0; ob < 2; ob++)
      for (int oc = 0; oc < 2; oc++) {
        gemm_cpu(ta, tb, m, n, k, alpha, mat_a, lda + oa, mat_b, ldb + ob, beta, mat_c, ldc + oc);
        if constexpr (std::is_same<T, float16_t>::value)
          GemmMatmulFp16(ta, tb, m, n, k, alpha, mat_a, lda + oa, mat_b, ldb + ob, beta, mat_c_res, ldc + oc,
                         workspace);
        else
          GemmMatmul(ta, tb, m, n, k, alpha, mat_a, lda + oa, mat_b, ldb + ob, beta, mat_c_res, ldc + oc, workspace);
        res = CompareData(mat_c_res, mat_c, m * n);
        max_res = std::max(max_res, res);
        if (res > 1e-4) {
          std::cout << "fail: oa=" << oa << " ob=" << ob << " oc=" << oc << "res=" << res << "\n";
        }
      }
  return max_res;
}

template <typename T>
unsigned long GemmRunner<T>::measure_matmul(int loops) {
  struct timespec start, end;
  int m = get_max_m();
  int n = get_max_n();
  int k = get_max_k();
  setup(m, n, k, 0, 0);
  clock_gettime(CLOCK_MONOTONIC, &start);
  for (int loop = 0; loop < loops; loop++) {
    for (int ta = 0; ta < 2; ta++) {
      for (int tb = 0; tb < 2; tb++) {
        if constexpr (std::is_same<T, float16_t>::value)
          GemmMatmulFp16(ta, tb, m, n, k, 1.0, mat_a, lda, mat_b, ldb, beta, mat_c, n, workspace);
        else
          GemmMatmul(ta, tb, m, n, k, 1.0, mat_a, lda, mat_b, ldb, beta, mat_c, n, workspace);
      }
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &end);
  clean();
  return (end.tv_sec - start.tv_sec) * 1000000000LL + end.tv_nsec - start.tv_nsec;
}

int main(int argc, char **argv) {
  GemmRunner<float16_t> gr;
  if (gr.read_args(argc, argv)) {
    for (int m = 1; m < gr.get_max_m(); m++) {
      for (int n = 1; n < gr.get_max_n(); n++) {
        for (int k = 1; k < gr.get_max_k(); k++) {
          for (int ta = 0; ta < 2; ta++) {
            for (int tb = 0; tb < 2; tb++) {
              //            if (pass) break;
              int size = std::min(std::min(m*k, n*k), 10);
              gr.setup(m, n, k, ta, tb, 2);
              //gr.PrintSome(size);
              float res = gr.run_test_matmul(m, n, k, ta, tb);
              std::cout << "test:" << m << "," << k << "," << n << "," << res << "\n";
              if (res > 1e-4)
                std::cout << "fail cfg: m=" << m << " n=" << n << " k=" << k << " ta=" << ta << " tb=" << tb
                          << std::endl;
              gr.clean();
            }
          }
        }
      }
    }
    if (gr.is_time_test()) {
      float val = static_cast<float>(gr.measure_matmul(10));
      std::cout << "measure matmul =" << val / 1000 / 10 << "us \n";
    }
  }
#if 0  
  if (res > 1e-4)
    std::cout << "Test Pass" << std::endl;
  else
    std::cout << "Test Failed" << std::endl;
#endif
  gr.clean();
  return 0;
}
