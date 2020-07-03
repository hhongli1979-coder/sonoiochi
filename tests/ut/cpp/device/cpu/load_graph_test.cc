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

#include <climits>
#include <cmath>
#include <iostream>
#include <memory>

#include "include/inference.h"
#include "mindspore/lite/schema/inner/ms_generated.h"
#include "mindspore/lite/schema/inner/op_generated.h"
#include "tests/ut/cpp/common/common_test.h"
#include "tools/lite/common/file_utils.h"
#include "utils/context/ms_context.h"
#include "utils/log_adapter.h"

namespace mindspore {
class TestGraph : public UT::Common {
 public:
  TestGraph() {}
};
// std::string RealPath(const char *path) {
//  if (path == nullptr) {
//    MS_LOG(ERROR) << "path is nullptr";
//    return "";
//  }
//  if ((strlen(path)) >= PATH_MAX) {
//    MS_LOG(ERROR) << "path is too long";
//    return "";
//  }
//  MS_LOG(INFO) << "=====string lens: ====" << strlen(path);
//  std::shared_ptr<char> resolvedPath(new (std::nothrow) char[PATH_MAX]{0});
//  if (resolvedPath == nullptr) {
//    MS_LOG(ERROR)<< "new resolvedPath failed";
//    return "";
//  }
//  MS_LOG(INFO) << "=====real path : " << std::string(path);
//  std::string realPath = realpath(path, resolvedPath.get());
//  if (realPath.empty()) {
//    MS_LOG(ERROR) << "Proto file path is  not valid";
//    return "";
//  }
//  MS_LOG(INFO) << "=====string lens: ====" << strlen(path);
//  std::string res = resolvedPath.get();
//
//  return res;
//}

char *ReadFile(const char *file, size_t *size) {
  if (file == nullptr) {
    // MS_LOG(ERROR)("file is nullptr");
    return nullptr;
  }
  MS_ASSERT(size != nullptr);
  //  std::string realPath = RealPath(file);
  std::string path = std::string(file);
  std::ifstream ifs(path);
  if (!ifs.good()) {
    // MS_LOG(ERROR)("file: %s is not exist", realPath.c_str());
    return nullptr;
  }

  if (!ifs.is_open()) {
    // MS_LOG(ERROR)("file: %s open failed", realPath.c_str());
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    // MS_LOG(ERRO5R)("malloc buf failed, file:%s", realPath.c_str());
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

void CompareOutput(float *output_data, std::string file_path) {
  size_t output_size;
  auto ground_truth =
      reinterpret_cast<float *>(ReadFile(file_path.c_str(), &output_size));
  size_t output_num = 1 * 32 * 28 * 28;  // output_size / sizeof(float);
  printf("output num : %zu\n", output_num);

  float error = 0;
  for (size_t i = 0; i < output_num; i++) {
    float abs = fabs(output_data[i] - ground_truth[i]);
    if (abs > 0.00001) {
      error += abs;
    }
  }
  error /= output_num;
  if (error < 0.005) {
    printf("Congratulations!! Output is equal to ground truth !\n");
    printf("bias: %f %%\n", error * 100);
  } else {
    printf("has accuracy error!\n");
    printf("%f %%\n", error * 100);
  }
}

TEST_F(TestGraph, LoadGraph) {
  auto msGraph = std::make_shared<lite::GraphDefT>();
  msGraph->name = "graph";
  auto msSubgraph = std::make_unique<lite::SubGraphDefT>();
  msSubgraph->name = "subGraph";

  auto node = std::make_unique<lite::OpDefT>();
  node->inputIndex = {0, 1};
  node->outputIndex = {2};
  node->attr.type = lite::OpT_Conv2D;
  auto attr = new lite::Conv2DT;
  attr->padMode = lite::PadMode_SAME;
  attr->channelIn = 3;
  attr->channelOut = 32;
  attr->format = lite::Format_NHWC;
  attr->strideH = 1;
  attr->strideW = 1;
  attr->kernelH = 3;
  attr->kernelW = 3;

  node->attr.value = attr;
  node->name = "Conv2D";
  node->fmkType = lite::FmkType_CAFFE;
  msSubgraph->nodes.emplace_back(std::move(node));

  msSubgraph->inputIndex = {0};
  msSubgraph->outputIndex = {2};
  MS_LOG(ERROR) << "OutData";

  auto input0 = std::make_unique<lite::TensorDefT>();
  input0->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  input0->format = lite::Format_NHWC;
  input0->dataType = TypeId::kNumberTypeFloat32;
  input0->dims = {1, 28, 28, 3};
  input0->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(input0));

  auto weight = std::make_unique<lite::TensorDefT>();
  weight->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  weight->format = lite::Format_KHWC;
  weight->dataType = TypeId::kNumberTypeFloat32;
  weight->dims = {32, 3, 3, 3};

  //================================================================
  size_t weight_size;
  std::string weight_path =
      "/home/yankai/codelib/serving/mindspore/tests/ut/cpp/kernel/cpu/arm/test_data/conv/convfp32_weight_32_3_3_3.bin";
  auto weight_data_temp =
      reinterpret_cast<float *>(ReadFile(weight_path.c_str(), &weight_size));
  weight->data.resize(sizeof(float) * 32 * 3 * 3 * 3);

  //================================================================
  memcpy(weight->data.data(), weight_data_temp, weight_size);
  weight->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(weight));

  auto output = std::make_unique<lite::TensorDefT>();
  output->refCount = 0;
  output->format = lite::Format_NHWC;
  output->dataType = TypeId::kNumberTypeFloat32;
  output->dims = {1, 28, 28, 32};
  output->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(output));
  msGraph->subgraphs.emplace_back(std::move(msSubgraph));

  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = lite::GraphDef::Pack(builder, msGraph.get());
  builder.Finish(offset);
  size_t size = builder.GetSize();
  const char *content = (char *)builder.GetBufferPointer();
  const std::string strstub = "";

  auto func_graph = inference::LoadModel(content, size, strstub);
  ASSERT_NE(nullptr, func_graph);
  auto session = inference::MSSession::CreateSession(kCPUDevice, 0);
  ASSERT_NE(nullptr, session);
  auto graphId = session->CompileGraph(func_graph);

  auto inTensor =
      std::shared_ptr<inference::MSTensor>(inference::MSTensor::CreateTensor(
          TypeId::kNumberTypeFloat32, {1, 28, 28, 3}));
  ASSERT_NE(nullptr, inTensor);
  ASSERT_EQ(sizeof(int) * (28*28*3), inTensor->Size());
  auto data = inTensor->MutableData();
  //===================================================
  size_t input_size;
  std::string input_path =
      "/home/yankai/codelib/serving/mindspore/tests/ut/cpp/kernel/cpu/arm/test_data/conv/convfp32_input_1_28_28_3.bin";
  auto input_data =
      reinterpret_cast<float *>(ReadFile(input_path.c_str(), &input_size));
  //===================================================
  memcpy(data, input_data, input_size);
  std::vector<std::shared_ptr<inference::MSTensor>> inputs;
  inputs.emplace_back(inTensor);
  auto outputs = session->RunGraph(graphId, inputs);
  ASSERT_EQ(1, outputs.size());
  ASSERT_EQ(1, outputs.front().size());
  auto runOutput = outputs.front().front();
  ASSERT_NE(nullptr, runOutput);
  ASSERT_EQ(28*28*32, runOutput->ElementsNum());
  ASSERT_EQ(TypeId::kNumberTypeFloat32, runOutput->data_type());
  auto *outData = reinterpret_cast<float *>(runOutput->MutableData());
  //===================================================
  size_t output_size;
  std::string output_path =
    "/home/yankai/codelib/serving/mindspore/tests/ut/cpp/kernel/cpu/arm/test_data/conv/convfp32_out_1_28_28_32.bin";
  auto output_data =
    reinterpret_cast<float *>(ReadFile(output_path.c_str(), &output_size));
  //===================================================
  ASSERT_EQ(output_size, runOutput->Size());
  for (size_t i = 0; i < runOutput->ElementsNum(); i++) {
    ASSERT_EQ(output_data[i], outData[i]);
  }
  MS_LOG(INFO) << "Passed";
}
}  // namespace mindspore
