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

#include <iostream>
#include <memory>
#include <vector>

#include "utils/log_adapter.h"
#include "common/common_test.h"

#include "src/common/file_utils.h"
#include "src/common/file_utils_ext.h"
#include "mindspore/lite/src/kernel_registry.h"
#include "mindspore/lite/src/ir/tensor.h"
#include "mindspore/lite/src/lite_kernel.h"
#include "mindspore/lite/src/runtime/kernel/arm/fp32/matmul.h"
#include "mindspore/lite/src/runtime/kernel/arm/opclib/matmul.h"

namespace mindspore {
class TestMatMulFp32 :  public mindspore::Common {
 public:
  TestMatMulFp32() {}
};

TEST_F(TestMatMulFp32, MatMulT00) {
  auto matmul_param = new MatMulParameter();
  // set parameters
  matmul_param->a_transpose_ = 0;
  matmul_param->b_transpose_ = 0;

  size_t mat_a_size;
  std::string mat_a_path = "./test_data/matmul/matmulfp32_a_4x10.bin";
  auto mat_a_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_a_path.c_str(), &mat_a_size));
  std::vector<int> dim_mat_a({4, 10});
  lite::tensor::Tensor mat_a_tensor(TypeId::kNumberTypeFloat32, dim_mat_a);
  mat_a_tensor.SetData(mat_a_data);

  size_t mat_b_size;
  std::string mat_b_path = "./test_data/matmul/matmulfp32_b_10x5.bin";
  auto mat_b_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_b_path.c_str(), &mat_b_size));
  std::vector<int> dim_mat_b({10, 5});
  lite::tensor::Tensor mat_b_tensor(TypeId::kNumberTypeFloat32, dim_mat_b);
  mat_b_tensor.SetData(mat_b_data);

  size_t output_data_size = 4 * 5;
  auto mat_c_data = new float[output_data_size];
  std::vector<int> dim_mat_c({4, 5});
  lite::tensor::Tensor mat_c_tensor(TypeId::kNumberTypeFloat32, dim_mat_c);
  mat_c_tensor.SetData(mat_c_data);

  std::vector<lite::tensor::Tensor *> inputs = {&mat_a_tensor, &mat_b_tensor};
  std::vector<lite::tensor::Tensor *> outputs = {&mat_c_tensor};

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  kernel::KernelKey desc = {kernel::kCPU, TypeId::kNumberTypeFloat32, schema::PrimitiveType_MatMul};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  auto kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(matmul_param), NULL, desc);

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  std::string output_path = "./test_data/matmul/matmulfp32_c_4x5.bin";
  int res = lite::CompareRelativeOutput(mat_c_data, output_path);

  EXPECT_EQ(res, 0);

  delete kernel;
  delete matmul_param;
  MS_LOG(INFO) << "TestMatMulFp32 passed";
}

TEST_F(TestMatMulFp32, MatMulT10) {
  auto matmul_param = new MatMulParameter();
  // set parameters
  matmul_param->a_transpose_ = 1;
  matmul_param->b_transpose_ = 0;

  size_t mat_a_size;
  std::string mat_a_path = "./test_data/matmul/matmulfp32_a_10x4.bin";
  auto mat_a_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_a_path.c_str(), &mat_a_size));
  std::vector<int> dim_mat_a({10, 4});
  lite::tensor::Tensor mat_a_tensor(TypeId::kNumberTypeFloat32, dim_mat_a);
  mat_a_tensor.SetData(mat_a_data);

  size_t mat_b_size;
  std::string mat_b_path = "./test_data/matmul/matmulfp32_b_10x5.bin";
  auto mat_b_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_b_path.c_str(), &mat_b_size));
  std::vector<int> dim_mat_b({10, 5});
  lite::tensor::Tensor mat_b_tensor(TypeId::kNumberTypeFloat32, dim_mat_b);
  mat_b_tensor.SetData(mat_b_data);

  size_t output_data_size = 4 * 5;
  auto mat_c_data = new float[output_data_size];
  std::vector<int> dim_mat_c({4, 5});
  lite::tensor::Tensor mat_c_tensor(TypeId::kNumberTypeFloat32, dim_mat_c);
  mat_c_tensor.SetData(mat_c_data);

  std::vector<lite::tensor::Tensor *> inputs = {&mat_a_tensor, &mat_b_tensor};
  std::vector<lite::tensor::Tensor *> outputs = {&mat_c_tensor};

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  kernel::KernelKey desc = {kernel::kCPU, TypeId::kNumberTypeFloat32, schema::PrimitiveType_MatMul};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  auto kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(matmul_param), NULL, desc);

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  std::string output_path = "./test_data/matmul/matmulfp32_c_4x5.bin";
  int res = lite::CompareRelativeOutput(mat_c_data, output_path);

  EXPECT_EQ(res, 0);

  delete kernel;
  delete matmul_param;
  MS_LOG(INFO) << "TestMatMulFp32 passed";
}

TEST_F(TestMatMulFp32, MatMulT01) {
  auto matmul_param = new MatMulParameter();
  // set parameters
  matmul_param->a_transpose_ = 0;
  matmul_param->b_transpose_ = 1;

  size_t mat_a_size;
  std::string mat_a_path = "./test_data/matmul/matmulfp32_a_4x10.bin";
  auto mat_a_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_a_path.c_str(), &mat_a_size));
  std::vector<int> dim_mat_a({4, 10});
  lite::tensor::Tensor mat_a_tensor(TypeId::kNumberTypeFloat32, dim_mat_a);
  mat_a_tensor.SetData(mat_a_data);

  size_t mat_b_size;
  std::string mat_b_path = "./test_data/matmul/matmulfp32_b_5x10.bin";
  auto mat_b_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_b_path.c_str(), &mat_b_size));
  std::vector<int> dim_mat_b({5, 10});
  lite::tensor::Tensor mat_b_tensor(TypeId::kNumberTypeFloat32, dim_mat_b);
  mat_b_tensor.SetData(mat_b_data);

  size_t output_data_size = 4 * 5;
  auto mat_c_data = new float[output_data_size];
  std::vector<int> dim_mat_c({4, 5});
  lite::tensor::Tensor mat_c_tensor(TypeId::kNumberTypeFloat32, dim_mat_c);
  mat_c_tensor.SetData(mat_c_data);

  std::vector<lite::tensor::Tensor *> inputs = {&mat_a_tensor, &mat_b_tensor};
  std::vector<lite::tensor::Tensor *> outputs = {&mat_c_tensor};

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  kernel::KernelKey desc = {kernel::kCPU, TypeId::kNumberTypeFloat32, schema::PrimitiveType_MatMul};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  auto kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(matmul_param), NULL, desc);

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  std::string output_path = "./test_data/matmul/matmulfp32_c_4x5.bin";
  int res = lite::CompareRelativeOutput(mat_c_data, output_path);

  EXPECT_EQ(res, 0);

  delete kernel;
  delete matmul_param;
  MS_LOG(INFO) << "TestMatMulFp32 passed";
}

TEST_F(TestMatMulFp32, MatMulT11) {
  auto matmul_param = new MatMulParameter();
  // set parameters
  matmul_param->a_transpose_ = 1;
  matmul_param->b_transpose_ = 1;

  size_t mat_a_size;
  std::string mat_a_path = "./test_data/matmul/matmulfp32_a_10x4.bin";
  auto mat_a_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_a_path.c_str(), &mat_a_size));
  std::vector<int> dim_mat_a({10, 4});
  lite::tensor::Tensor mat_a_tensor(TypeId::kNumberTypeFloat32, dim_mat_a);
  mat_a_tensor.SetData(mat_a_data);

  size_t mat_b_size;
  std::string mat_b_path = "./test_data/matmul/matmulfp32_b_5x10.bin";
  auto mat_b_data = reinterpret_cast<float *>(mindspore::lite::ReadFile(mat_b_path.c_str(), &mat_b_size));
  std::vector<int> dim_mat_b({5, 10});
  lite::tensor::Tensor mat_b_tensor(TypeId::kNumberTypeFloat32, dim_mat_b);
  mat_b_tensor.SetData(mat_b_data);

  size_t output_data_size = 4 * 5;
  auto mat_c_data = new float[output_data_size];
  std::vector<int> dim_mat_c({4, 5});
  lite::tensor::Tensor mat_c_tensor(TypeId::kNumberTypeFloat32, dim_mat_c);
  mat_c_tensor.SetData(mat_c_data);

  std::vector<lite::tensor::Tensor *> inputs = {&mat_a_tensor, &mat_b_tensor};
  std::vector<lite::tensor::Tensor *> outputs = {&mat_c_tensor};

  // runtime part
  printf("Calculating runtime cost...\n");
  uint64_t time_avg = 0;

  kernel::KernelKey desc = {kernel::kCPU, TypeId::kNumberTypeFloat32, schema::PrimitiveType_MatMul};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  auto kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(matmul_param), NULL, desc);

  // warm up loop
  for (int i = 0; i < 3; i++) {
    kernel->Run();
  }

  int loop_count = 100;
  auto time_start = mindspore::lite::GetTimeUs();
  for (int i = 0; i < loop_count; i++) {
    kernel->Run();
  }
  auto time_end = mindspore::lite::GetTimeUs();
  auto cost = time_end - time_start;
  time_avg = cost / loop_count;
  printf("single thread running time : %f ms\n", time_avg / 1000.0f);

  std::string output_path = "./test_data/matmul/matmulfp32_c_4x5.bin";
  int res = lite::CompareRelativeOutput(mat_c_data, output_path);

  EXPECT_EQ(res, 0);

  delete kernel;
  delete matmul_param;
  MS_LOG(INFO) << "TestMatMulFp32 passed";
}

}  // namespace mindspore
