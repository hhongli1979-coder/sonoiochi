#include <iostream>
#include "tests/ut/cpp/common/common_test.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/src/runtime/opencl/opencl_runtime.h"
#include "mindspore/lite/src/backend/opencl/subgraph_opencl_kernel.h"
#include "mindspore/lite/src/backend/opencl/kernel/arithmetic.h"

// #define LOG_DATA
#define ZERO_COPY

using namespace mindspore::kernel;
using namespace mindspore::lite;
using namespace mindspore;


namespace mindspore {
class TestOpenCLRuntime : public UT::Common {
 public:
  TestOpenCLRuntime() {}
};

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
  std::cout << std::endl << std::endl;;
#endif
}

TEST_F(TestOpenCLRuntime, AddTest) {
  std::vector<tensor::Tensor *> inputs;
  std::vector<tensor::Tensor *> outputs;
  OpParameter *opParameter;

  std::vector<int> shape = {1, 3, 32, 32};
  tensor::Tensor *tensor_a = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape, schema::Format_NCHW, schema::NodeType_ValueNode);
  tensor::Tensor *tensor_b = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape, schema::Format_NCHW, schema::NodeType_ValueNode);
  tensor::Tensor *tensor_c = new tensor::Tensor(TypeId(kNumberTypeFloat32), shape, schema::Format_NCHW, schema::NodeType_ValueNode);
  int64_t element_num = tensor_a->ElementsNum();

  float *data_a = new float[element_num];
  float *data_b = new float[element_num];
  float *data_c_cpu = new float[element_num];
  float *data_c_ocl = new float[element_num];

  InitData(data_a, element_num);
  InitData(data_b, element_num);
  memset(data_c_ocl, 0, sizeof(float) * element_num);

  ArithmeticFp32Add(data_a, data_b, data_c_cpu, element_num);

  LogData(data_a, 10, "Data A : ");
  LogData(data_b, 10, "Data B : ");
  LogData(data_c_cpu, 10, "CPU compute : ");

  inputs.push_back(tensor_a);
  inputs.push_back(tensor_b);
  outputs.push_back(tensor_c);

  ArithmeticParameter arithmetic_param;
  arithmetic_param.ndim_ = 4;

  auto ocl_runtime = opencl::OpenCLRuntime::GetInstance();
  ocl_runtime->Init();

  cl::CommandQueue *command_queue = ocl_runtime->GetDefaultCommandQueue();
  OpenCLAllocator *allocator = dynamic_cast<OpenCLAllocator *>(ocl_runtime->GetAllocator());
  auto *arith_kernel = new ArithmeticOpenCLKernel((OpParameter *)(&arithmetic_param), inputs, outputs);
  arith_kernel->Init();
  std::vector<LiteKernel *> kernels{arith_kernel};

  auto *kernel = new SubGraphOpenCLKernel(inputs, outputs, kernels, kernels, kernels);
  kernel->Init();

#if 0
#ifdef ZERO_COPY
  for (auto &tensor : inputs) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->MapBuffer(*buffer, CL_MAP_WRITE, tensor->Size(),
                           command_queue, true);
  }
  memcpy(inputs[0]->Data(), data_a, sizeof(float) * element_num);
  memcpy(inputs[1]->Data(), data_b, sizeof(float) * element_num);
  for (auto &tensor : inputs) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->UnmapBuffer(*buffer, tensor->Data(), command_queue);
  }
#else
  ocl_runtime->CopyHostMemToDevice(allocator->GetDeviceBuffer(inputs[0]->Data()), data_a , inputs[0]->Size());
  ocl_runtime->CopyHostMemToDevice(allocator->GetDeviceBuffer(inputs[1]->Data()), data_b , inputs[1]->Size());
#endif
#else
  memcpy(inputs[0]->Data(), data_a, sizeof(float) * element_num);
  memcpy(inputs[1]->Data(), data_b, sizeof(float) * element_num);
#endif

  kernel->Run();

#if 0
#ifdef ZERO_COPY
  for (auto &tensor : outputs) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->MapBuffer(*buffer, CL_MAP_READ, tensor->Size(),
                           command_queue, true);
  }
  memcpy(data_c_ocl, outputs[0]->Data(), sizeof(float) * element_num);
  for (auto &tensor : outputs) {
    cl::Buffer *buffer = static_cast<cl::Buffer *>(allocator->GetDeviceBuffer(tensor->Data()));
    ocl_runtime->UnmapBuffer(*buffer, tensor->Data(), command_queue);
  }
#else
  ocl_runtime->CopyDeviceMemToHost(data_c_ocl, allocator->GetDeviceBuffer(outputs[0]->Data()), outputs[0]->Size());
#endif
#else
  memcpy(data_c_ocl, outputs[0]->Data(), sizeof(float) * element_num);
#endif
  // ocl_runtime->SyncCommandQueue();
  LogData(data_c_ocl, 10, "OpenCL compute : ");
  bool cmp = DataCompare(data_c_cpu, data_c_ocl, element_num);
  MS_LOG(INFO) << "Compare " << (cmp ? "success!" : "failed!");
  ASSERT_TRUE(cmp);

  // free
  delete data_a;
  delete data_b;
  delete data_c_cpu;
  delete data_c_ocl;

  delete kernel;
  delete arith_kernel;

  for (auto tensor : inputs) {
    delete tensor;
  }
  for (auto tensor : outputs) {
    delete tensor;
  }
}

} // namespace mindspore
