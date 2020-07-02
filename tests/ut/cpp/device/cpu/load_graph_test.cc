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
#include "tests/ut/cpp/common/common_test.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/schema/inner/ms_generated.h"
#include "mindspore/lite/schema/inner/op_generated.h"
#include "tools/lite/common/file_utils.h"
#include "utils/context/ms_context.h"

#include "include/inference.h"

namespace mindspore {
class TestGraph : public UT::Common {
 public:
  TestGraph() {}
};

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
  attr->channelIn = 1;
  attr->channelOut = 1;
  attr->format = lite::Format_NHWC;
  attr->strideH = 1;
  attr->strideW = 1;
  attr->kernelH = 2;
  attr->kernelW = 2;

  node->attr.value = attr;
  node->name = "Conv2D";
  node->fmkType = lite::FmkType_CAFFE;
  msSubgraph->nodes.emplace_back(std::move(node));

  msSubgraph->inputIndex = {0};
  msSubgraph->outputIndex = {2};
  MS_LOG(ERROR) << "OutData";

  auto input0 = std::make_unique<lite::TensorDefT>();
  input0->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  input0->format = lite::Format_NCHW;
  input0->dataType = TypeId::kNumberTypeFloat32;
  input0->dims = {1, 1, 5, 5};
  input0->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(input0));

  auto weight = std::make_unique<lite::TensorDefT>();
  weight->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  weight->format = lite::Format_KHWC;
  weight->dataType = TypeId::kNumberTypeFloat32;
  weight->dims = {1, 2, 2, 1};
  weight->data.resize(sizeof(float) * 4);
  std::vector<float> weight_data = {1, 2, 3, 4};
  memcpy(weight->data.data(), weight_data.data(), sizeof(int) * 4);
  weight->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(weight));

  auto output = std::make_unique<lite::TensorDefT>();
  output->refCount = 0;
  output->format = lite::Format_NCHW;
  output->dataType = TypeId::kNumberTypeFloat32;
  output->dims = {1, 1, 5, 5};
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
    std::shared_ptr<inference::MSTensor>(inference::MSTensor::CreateTensor(TypeId::kNumberTypeFloat32, {1, 1, 5, 5}));
  ASSERT_NE(nullptr, inTensor);
  ASSERT_EQ(sizeof(int) * 25, inTensor->Size());
  auto data = inTensor->MutableData();
  std::vector<float> input_data = {1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5};
  memcpy(data, input_data.data(), sizeof(int) * 25);
  std::vector<std::shared_ptr<inference::MSTensor>> inputs;
  inputs.emplace_back(inTensor);
  auto outputs = session->RunGraph(graphId, inputs);
}
}  // namespace mindspore
