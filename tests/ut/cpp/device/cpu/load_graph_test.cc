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
#include "common/common_test.h"
#include "utils/log_adapter.h"
#include "mindspore/lite/src/graph.h"
#include "mindspore/lite/src/executor.h"
#include "mindspore/lite/schema/inner/ms_generated.h"
#include "tools/lite/fb_to_anf/minnie_build_graph.h"
#include "tools/lite/common/file_utils.h"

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
  node->attr.value = new lite::Conv2DT;
  node->name = "Conv2D";
  node->fmkType = lite::FmkType_CAFFE;
  msSubgraph->nodes.emplace_back(std::move(node));

  msSubgraph->inputIndex = {0};
  msSubgraph->outputIndex = {2};
  MS_LOG(ERROR) << "OutData";

  auto input0 = std::make_unique<lite::TensorDefT>();
  input0->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  input0->format = lite::Format_NCHW;
  input0->dataType = TypeId::kNumberTypeFloat;
  input0->dims = {1, 1, 2, 2};
  input0->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(input0));

  auto input1 = std::make_unique<lite::TensorDefT>();
  input1->refCount = lite::MSCONST_WEIGHT_REFCOUNT;
  input1->format = lite::Format_NCHW;
  input1->dataType = TypeId::kNumberTypeFloat;
  input1->dims = {1, 1, 2, 2};
  input1->offset = -1;
  input1->data.resize(16);
  msSubgraph->allTensors.emplace_back(std::move(input1));

  auto output = std::make_unique<lite::TensorDefT>();
  output->refCount = 0;
  output->format = lite::Format_NCHW;
  output->dims = {1, 1, 2, 2};
  output->offset = -1;
  msSubgraph->allTensors.emplace_back(std::move(output));
  msGraph->subgraphs.emplace_back(std::move(msSubgraph));

  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = lite::GraphDef::Pack(builder, msGraph.get());
  builder.Finish(offset);
  int size = builder.GetSize();
  auto *content = builder.GetBufferPointer();
  mindspore::device::Context context;
  context.allocator = nullptr;
  context.deviceCtx.type = mindspore::device::DeviceType::DT_CPU;
//  auto *graph = device::Graph::CreateGraph(content, size, &context);
//  ASSERT_NE(nullptr, graph);
//  auto &inputs = graph->GetInputs();
//  for (auto *tensor : inputs) {
//    memset(tensor->Data(), 0, tensor->Size());
//  }
//  auto ret = mindspore::device::ExecuteKernels(*graph);
//  ASSERT_EQ(0, ret);
//  auto &outputs = graph->GetOutputs();
//  ASSERT_EQ(1, outputs.size());
//  auto *outputTensor = outputs.front();
//  ASSERT_NE(nullptr, outputTensor);
//  ASSERT_EQ(16, outputTensor->Size());
//  ASSERT_EQ(4, outputTensor->ElementsNum());
//  auto *outData = (float *)outputTensor->Data();
//  for (size_t i = 0; i < outputTensor->ElementsNum(); i++) {
//    MS_LOG(INFO) << "OutData[" << i << "]=" << outData[i];
//    ASSERT_EQ(0, outData[i]);
//  }
}
}  // namespace mindspore
