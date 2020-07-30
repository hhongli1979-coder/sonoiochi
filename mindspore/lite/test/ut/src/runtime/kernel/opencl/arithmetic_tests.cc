#include "tests/ut/cpp/kernel/opencl/opencl_kernel_tests.h"
#include "mindspore/lite/src/runtime/kernel/opencl/kernel/arithmetic.h"

// #define LOG_DATA

using namespace mindspore::kernel;
using namespace mindspore::lite;
using namespace mindspore;

namespace mindspore {

void ArithmeticFp32BiasAdd(const float *input_a, const float input_b, float *output, const int N, const int C) {
  int c_stride = (C + C4NUM - 1) / C4NUM * C4NUM;
  for (int n = 0; n < N; n++) {
    for (int c = 0; c < C; c++) {
      output[n * c_stride + c] = input_a[n * c_stride + c] + input_b;
    }
  }
}

void ArithmeticFp32Add(const float *a, const float *b, float *c, const int size) {
  for (int i = 0; i < size; i++) {
    c[i] = a[i] + b[i];
  }
}

bool DataCompare(const float *a, const float *b, const int size, const float accuracy = 1e-4) {
  for (int i = 0; i < size; i++) {
    auto diff = fabs(a[i] - b[i]);
    if (diff > accuracy) {
      MS_LOG(ERROR) << "compare failed at " << i << " exp " << a[i] << " bug got " << b[i];
      return false;
    }
  }
  return true;
}

void InitData(void *data, const int size) {
  float *data_float = (float *)data;
  for (int i = 0; i < size; i++) {
    data_float[i] = ((int)rand()) % 100;
  }
}

void LogData(const void *data, const int size, const std::string prefix) {
#ifdef LOG_DATA
  std::cout << prefix;
  float *data_float = (float *)data;
  for (int i = 0; i < size; i++) {
    std::cout << data_float[i] << ",";
  }
  std::cout << std::endl << std::endl;
#endif
}

void TestCase(const std::vector<int> &shape_a, const std::vector<int> &shape_b) {
  auto ocl_runtime = opencl::OpenCLRuntime::GetInstance();

  bool is_bias_add = shape_b.empty();
  auto tensorType = schema::NodeType_ValueNode;

  lite::tensor::Tensor *tensor_a =
    new lite::tensor::Tensor(kNumberTypeFloat32, shape_a, schema::Format_NHWC4, tensorType);
  lite::tensor::Tensor *tensor_b =
    new lite::tensor::Tensor(kNumberTypeFloat32, shape_b, schema::Format_NHWC4, tensorType);
  lite::tensor::Tensor *tensor_c =
    new lite::tensor::Tensor(kNumberTypeFloat32, shape_a, schema::Format_NHWC4, tensorType);
  int64_t element_num = tensor_a->ElementsC4Num();
  int64_t element_num_b = is_bias_add ? 1 : tensor_b->ElementsC4Num();

  float *data_a = new float[element_num];
  float *data_b = new float[element_num_b];
  float *data_c_cpu = new float[element_num];
  float *data_c_ocl = new float[element_num];

  InitData(data_a, element_num);
  InitData(data_b, element_num_b);
  memset(data_c_ocl, 0, sizeof(float) * element_num);

  LogData(data_a, 10, "Data A : ");
  LogData(data_b, tensor_b->shape().empty() ? 1 : 10, "Data B : ");
  LogData(data_c_cpu, 10, "CPU compute : ");

  if (is_bias_add) {
    ArithmeticFp32BiasAdd(data_a, static_cast<float *>(data_b)[0], data_c_cpu, element_num / C4NUM,
                          tensor_a->Channel());
  } else {
    ArithmeticFp32Add(data_a, data_b, data_c_cpu, element_num);
  }

  LogData(data_a, 10, "Data A : ");
  LogData(data_b, tensor_b->shape().empty() ? 1 : 10, "Data B : ");
  LogData(data_c_cpu, 10, "CPU compute : ");

  std::vector<lite::tensor::Tensor *> inputs = {tensor_a};
  if (!is_bias_add) {
    inputs.push_back(tensor_b);
  } else {
    tensor_b->MallocData();
    memcpy(tensor_b->Data(), data_b, sizeof(float));
  }
  std::vector<lite::tensor::Tensor *> outputs = {tensor_c};

  ArithmeticParameter *arithmetic_param = new ArithmeticParameter();
  arithmetic_param->ndim_ = 4;
  arithmetic_param->op_parameter.type_ = PrimitiveType_Add;

  std::vector<lite::tensor::Tensor *> arithmetic_inputs = {tensor_a, tensor_b};
  lite::Context ctx;
  auto *arith_kernel = new ArithmeticOpenCLKernel((OpParameter *)(arithmetic_param), arithmetic_inputs, outputs, &ctx);
  arith_kernel->Init();

  std::vector<LiteKernel *> kernels{arith_kernel};
  auto *kernel = new SubGraphOpenCLKernel(inputs, outputs, kernels, kernels, kernels);
  kernel->Init();

  memcpy(inputs[0]->Data(), data_a, sizeof(float) * element_num);
  if (!is_bias_add) {
    memcpy(inputs[1]->Data(), data_b, sizeof(float) * element_num_b);
  }

  kernel->Run();

  memcpy(data_c_ocl, outputs[0]->Data(), sizeof(float) * element_num);

  // ocl_runtime->SyncCommandQueue();
  LogData(data_c_ocl, 10, "OpenCL compute : ");
  bool cmp = DataCompare(data_c_cpu, data_c_ocl, element_num);
  MS_LOG(INFO) << "Compare " << (cmp ? "success!" : "failed!");
  ASSERT_TRUE(cmp);

  // free
  delete[] data_a;
  delete[] data_b;
  delete[] data_c_cpu;
  delete[] data_c_ocl;

  delete kernel;
  delete arith_kernel;

  for (auto tensor : inputs) {
    delete tensor;
  }
  for (auto tensor : outputs) {
    delete tensor;
  }
  opencl::OpenCLRuntime::DeleteInstance();
}

TEST_F(TestOpenCLKernel, AddTest) {
  const std::vector<int> &shape_a = {1, 4, 128, 128};
  const std::vector<int> &shape_b = {1, 4, 128, 128};
  TestCase(shape_a, shape_b);
}
TEST_F(TestOpenCLKernel, BiasAddTest) {
  const std::vector<int> &shape_a = {1, 128, 128, 1};
  const std::vector<int> &shape_b = {};
  TestCase(shape_a, shape_b);
}
}  // namespace mindspore
