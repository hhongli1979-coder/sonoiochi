#include <stdlib.h>
#include <getopt.h>
#include <iostream>
#include <fstream>
#include <tuple>
#include <filesystem>
#include <map>
#include "include/train_session.h"
#include "include/train_model.h"
#include "include/ms_tensor.h"
#include "include/context.h"
#include "gemm.h"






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



static void gemm_nn(int M, int N, int K, float alpha, float *mat_a, int lda, float *mat_B, int ldb, float *mat_c,
                    int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (k = 0; k < K; ++k) {
      float a = alpha * mat_a[i * lda + k];
      for (j = 0; j < N; ++j) {
        mat_c[i * ldc + j] += a * mat_B[k * ldb + j];
      }
    }
  }
}

static void gemm_nt(int M, int N, int K, float alpha, float *mat_a, int lda, float *mat_b, int ldb, float *mat_c,
                    int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      float sum = 0;
      for (k = 0; k < K; ++k) {
        sum += alpha * mat_a[i * lda + k] * mat_b[j * ldb + k];
      }
      mat_c[i * ldc + j] += sum;
    }
  }
}

static void gemm_tn(int M, int N, int K, float alpha, float *mat_a, int lda, float *mat_b, int ldb, float *mat_c,
                    int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (k = 0; k < K; ++k) {
      float a = alpha * mat_a[k * lda + i];
      for (j = 0; j < N; ++j) {
        mat_c[i * ldc + j] += a * mat_b[k * ldb + j];
      }
    }
  }
}

static void gemm_tt(int M, int N, int K, float alpha, float *mat_a, int lda, float *mat_b, int ldb, float *mat_c,
                    int ldc) {
  int i, j, k;
  for (i = 0; i < M; ++i) {
    for (j = 0; j < N; ++j) {
      float sum = 0;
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

void gemm_cpu(int transpose_a, int transpose_b, int M, int N, int K, float alpha, float *mat_a, int lda, float *mat_b,
          int ldb, float beta, float *mat_c, int ldc) {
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
      gemm_nn(1, N, K, alpha, mat_a + t * lda, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    } else if (transpose_a && !transpose_b) {
      gemm_tn(1, N, K, alpha, mat_a + t, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    } else if (!transpose_a && transpose_b) {
      gemm_nt(1, N, K, alpha, mat_a + t * lda, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    } else {
      gemm_tt(1, N, K, alpha, mat_a + t, lda, mat_b, ldb, mat_c + t * ldc, ldc);
    }
  }
}




class GemmRunner {
 public:
  bool read_args(int argc, char *argv[]);
  void setup(int m, int n, int k, int ta, int tb);
  void clean();
  bool run_test(int m, int n, int k, int ta, int tb);
  int get_max_m() { return m_max; }
  int get_max_n() { return n_max; }
  int get_max_k() { return k_max; }
  void fill_rnd_data(float *src, unsigned int size) {
    for (int i = 0; i < size; i++) src[i] = (((float)rand() / (float)RAND_MAX) - 0.5) * 10.f;
  }

 private:
  void usage();
  bool CompareData(float *output_data, float *correct_data, int data_size);
  int m_max = 10;
  int n_max = 10;
  int k_max = 10;
  float alpha = 1.f;
  float beta = 0.f;
  int lda;
  int ldb;
  int ldc;
  float *mat_a = nullptr;
  float *mat_b = nullptr;
  float *mat_c_gt = nullptr;
  float *mat_c = nullptr;
};


bool GemmRunner::CompareData(float *output_data, float *correct_data, int data_size) {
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
  if (error > 1e-4) {
    std::cout << "Error to high " << error << std::endl;
    return true;
  }
  return false;
}


void GemmRunner::usage() {
  std::cout << "Usage: GemmRunner -m<max_size> -n <max_size>"
            << "-k <max_size> -a <alpha> -b (beta)\n";
}

void GemmRunner::setup(int m, int n, int k, int ta, int tb) {
  ldc = n;
  lda = m;
  if (ta == 0)
    lda = k;
  ldb = k;
  if (tb == 0)
    ldb = n;

  mat_a = (float*)malloc(sizeof(float) * m * k);
  mat_b = (float*)malloc(sizeof(float) * k * n);
  mat_c = (float*)malloc(sizeof(float) * m * n);
  mat_c_gt =  (float*)malloc(sizeof(float) * m * n);
  fill_rnd_data(mat_a, m * k);
  fill_rnd_data(mat_b, n * k);
  fill_rnd_data(mat_c, m * n);
  memcpy(mat_c_gt, mat_c, sizeof(float) * m * n);
}

void GemmRunner::clean() {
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
  if (mat_c_gt != nullptr) {
    free(mat_c_gt);
    mat_c_gt = nullptr;
  }
}
bool GemmRunner::read_args(int argc, char *argv[]) {
  int opt;
  while ((opt = getopt(argc, argv, "m:n:k:a:b")) != -1) {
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
      case 'h':
      default:
        usage();
        return false;
    }
  }
  return true;
}

bool GemmRunner::run_test(int m, int n, int k, int ta, int tb) {
  gemm_cpu(ta, tb, m, n, k, alpha, mat_a, lda, mat_b, ldb, beta, mat_c_gt, ldc);
  gemm(ta, tb, m, n, k, alpha, mat_a, lda, mat_b, ldb, beta, mat_c, ldc);

  return CompareData(mat_c_gt, mat_c,  m * n);
}

int main(int argc, char **argv) {
  GemmRunner gr;
  bool pass = false;
  if (gr.read_args(argc, argv)) {
    for (int m = 10; m < gr.get_max_m(); m++) {
      for (int n = 1; n < gr.get_max_n(); n++) {
        for (int k = 1; k < gr.get_max_k(); k++) {
          for (int ta = 0; ta < 2; ta++) {
            for (int tb = 0; tb < 2; tb++) {
              gr.setup(m, n, k, ta, tb);
              bool fail = gr.run_test(m, n, k, ta, tb);
              if(fail)
                std::cout << "fail cfg: m=" << m << " n=" << n << " k=" << k << " ta=" << ta << " tb=" << tb << std::endl;
              pass |= fail;
              gr.clean();
            }
          }
        }
      }
    }
  }
  if (pass == false)
    std::cout << "Test Pass" << std::endl;
  else
    std::cout << "Test Failed" << std::endl;

  return 0;
}
