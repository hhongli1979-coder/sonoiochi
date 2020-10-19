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
#include <dirent.h>
#include <climits>
#include <cmath>
#include <iostream>
#include <fstream>
#include <memory>
#include <string>
#include <functional>

#include "schema/inner/model_generated.h"
#include "include/model.h"
#include "include/train_session.h"
#include "include/context.h"
#include "include/errorcode.h"
#include "create_tuning.h"
#include "tools/common/storage.h"
#include "src/common/file_utils.h"

//             INPUT(0)
//                V
//        +-------------+
//        |     ReLU    |
//        +-------------+
//  +---output(1) V
//  |             V   V weights(2) <----+
//  |     +-------------+               |
//  |     |    MatMul   |               |
//  |     +-------------+               |
//  |   output(3) V                     |
//  |             V   V weights(4)<-+   |
//  |     +-------------+           |   |
//  |     |    Bias     |           |   |
//  |     +-------------+           |   |
//  |   output(5) V                 |   |
//  |             V   V LABELS(6)   |   |
//  |     +-------------+           |   |
//  |     | CrossEntropy|           |   |
//  |     +-------------+           |   |
//  |  +-dy(7) V  V------------------------->Loss (14)
//  |  |       V                    |   |
//  |  |  +-------------+           |   |
//  |  |  |  BiasGrad   |           |   |
//  |  |  +-------------+           |   |
//  |  |          V db(8)           |   |
//  |  |          +--------Update---+   |
//  |  +-------+                        |
//  +------V   V                        |
//        +-------------+               |
//        |  MatMul     |               |
//        +-------------+               |
//               V dw(9)                |
//               +-----------Update-----+

using Model = mindspore::lite::Model;
using mindspore::schema::CNodeT;
using mindspore::schema::MetaGraphT;

static char *ReadFile(const char *file, size_t *size) {
  if (file == nullptr) {
    std::cerr << "file is nullptr";
    return nullptr;
  }
  assert(size != nullptr);
  std::string realPath(file);
  std::ifstream ifs(realPath);
  if (!ifs.good()) {
    std::cerr << "file: " << realPath << " is not exist";
    return nullptr;
  }

  if (!ifs.is_open()) {
    std::cerr << "file: " << realPath << " open failed";
    return nullptr;
  }

  ifs.seekg(0, std::ios::end);
  *size = ifs.tellg();
  std::unique_ptr<char[]> buf(new (std::nothrow) char[*size]);
  if (buf == nullptr) {
    std::cerr << "malloc buf failed, file: " << realPath;
    ifs.close();
    return nullptr;
  }

  ifs.seekg(0, std::ios::beg);
  ifs.read(buf.get(), *size);
  ifs.close();

  return buf.release();
}

Model *CreateTuning(int feature_dim, int num_classes, int batch_size) {
  const int BATCH_SIZE = batch_size;
  const int NUM_CLASSES = num_classes;
  const int FEATURE_SIZE = feature_dim;
  auto meta_graph = std::make_shared<mindspore::schema::MetaGraphT>();
  meta_graph->name = "graph";
  // define nodes
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {0};
    node->outputIndex = {1};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_Activation;
    auto primitive = new mindspore::schema::ActivationT;
    primitive->type = mindspore::schema::ActivationType_RELU;
    node->primitive->value.value = primitive;
    node->name = "ReLU";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {1, 2};
    node->outputIndex = {3};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_MatMul;
    auto primitive = new mindspore::schema::MatMulT;
    primitive->transposeA = false;
    primitive->transposeB = true;
    node->primitive->value.value = primitive;
    node->name = "MatMul1";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {3, 4};
    node->outputIndex = {5};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_BiasAdd;
    auto primitive = new mindspore::schema::BiasAddT;
    primitive->axis.push_back(0);
    node->primitive->value.value = primitive;
    node->name = "BiasAdd";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {5, 6};
    node->outputIndex = {14, 7};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_SoftmaxCrossEntropy;
    auto primitive = new mindspore::schema::SoftmaxCrossEntropyT;
    primitive->axis.push_back(0);
    node->primitive->value.value = primitive;
    node->name = "SoftmaxCrossEntropy";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {7};
    node->outputIndex = {8};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_BiasGrad;
    auto primitive = new mindspore::schema::BiasGradT;
    primitive->axis.push_back(0);
    node->primitive->value.value = primitive;
    node->name = "BiasGrad";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {7, 1};
    node->outputIndex = {9};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_MatMul;
    auto primitive = new mindspore::schema::MatMulT;
    primitive->transposeA = true;
    primitive->transposeB = false;
    node->primitive->value.value = primitive;
    node->name = "MatMul2";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {2, 10, 11, 9, 12};
    node->outputIndex = {};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_ApplyMomentum;
    auto primitive = new mindspore::schema::ApplyMomentumT;
    node->primitive->value.value = primitive;
    node->name = "Momentum";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  {
    auto node = std::make_unique<mindspore::schema::CNodeT>();
    node->inputIndex = {4, 13, 11, 8, 12};
    node->outputIndex = {};
    node->primitive = std::make_unique<mindspore::schema::PrimitiveT>();
    node->primitive->value.type = mindspore::schema::PrimitiveType_ApplyMomentum;
    auto primitive = new mindspore::schema::ApplyMomentumT;
    node->primitive->value.value = primitive;
    node->name = "Momentum";
    meta_graph->nodes.emplace_back(std::move(node));
  }
  meta_graph->inputIndex = {6, 0};  // XXX TODO why is it reverse?
  meta_graph->outputIndex = {5, 14};
  const int NUM_OF_OUTPUTS = 2;

  auto input0 = std::make_unique<mindspore::schema::TensorT>();
  input0->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
  input0->format = mindspore::schema::Format_NHWC;
  input0->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input0->dims = {BATCH_SIZE, FEATURE_SIZE};
  input0->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(input0));
  // tensor 1 - relu
  auto relu_out = std::make_unique<mindspore::schema::TensorT>();
  relu_out->nodeType = mindspore::schema::NodeType::NodeType_Parameter;
  relu_out->format = mindspore::schema::Format_NHWC;
  relu_out->dataType = mindspore::TypeId::kNumberTypeFloat32;
  relu_out->dims = {BATCH_SIZE, FEATURE_SIZE};
  relu_out->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(relu_out));
  // tensor 2 - matmul weights
  auto weight = std::make_unique<mindspore::schema::TensorT>();
  weight->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
  weight->format = mindspore::schema::Format_KHWC;
  weight->dataType = mindspore::TypeId::kNumberTypeFloat32;
  weight->dims = {NUM_CLASSES, FEATURE_SIZE};
  size_t weight_size = NUM_CLASSES * FEATURE_SIZE * sizeof(float);
  weight->data.resize(weight_size);
  auto data = reinterpret_cast<float *>(weight->data.data());
  for (int i = 0; i < NUM_CLASSES * FEATURE_SIZE; i++) {
    data[i] = ((float)rand() / RAND_MAX - 0.5) * 2.0;
  }
  meta_graph->allTensors.emplace_back(std::move(weight));

  // tensor 3 - matmul
  auto input3 = std::make_unique<mindspore::schema::TensorT>();
  input3->nodeType = mindspore::schema::NodeType::NodeType_Parameter;
  input3->format = mindspore::schema::Format_NHWC;
  input3->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input3->dims = {BATCH_SIZE, NUM_CLASSES};
  input3->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(input3));
  // tensor 4 - fc bias
  auto bias = std::make_unique<mindspore::schema::TensorT>();
  bias->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
  bias->format = mindspore::schema::Format_NHWC;
  bias->dataType = mindspore::TypeId::kNumberTypeFloat32;
  bias->dims = {NUM_CLASSES};
  bias->offset = -1;
  size_t bias_size = NUM_CLASSES * sizeof(float);
  bias->data.resize(bias_size);
  data = reinterpret_cast<float *>(bias->data.data());
  for (int i = 0; i < NUM_CLASSES; i++) {
    data[i] = ((float)rand() / RAND_MAX - 0.5) * 2.0;
  }
  meta_graph->allTensors.emplace_back(std::move(bias));

  // tensor 5 - bias_add
  auto input5 = std::make_unique<mindspore::schema::TensorT>();
  input5->nodeType = mindspore::schema::NodeType::NodeType_Parameter;
  input5->format = mindspore::schema::Format_NHWC;
  input5->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input5->dims = {BATCH_SIZE, NUM_CLASSES};
  input5->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(input5));
  // tensor 6 - Label
  {
    auto label = std::make_unique<mindspore::schema::TensorT>();
    label->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
    label->format = mindspore::schema::Format_NHWC;
    label->dataType = mindspore::TypeId::kNumberTypeFloat32;
    label->dims = {BATCH_SIZE};
    label->offset = -1;
    label->data.resize(BATCH_SIZE * NUM_CLASSES * sizeof(float));
    int *data = reinterpret_cast<int *>(label->data.data());
    for (int i = 0; i < BATCH_SIZE; i++)
      for (int j = 0; j < NUM_CLASSES; j++) *(data + i * NUM_CLASSES + j) = j;
    meta_graph->allTensors.emplace_back(std::move(label));
  }
  // tensor 7 - Softmaxentropy
  auto input7 = std::make_unique<mindspore::schema::TensorT>();
  input7->nodeType = mindspore::schema::NodeType::NodeType_Parameter;
  input7->format = mindspore::schema::Format_NHWC;
  input7->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input7->dims = {BATCH_SIZE, NUM_CLASSES};
  input7->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(input7));
  // tensor 8 - biasGrad
  auto input8 = std::make_unique<mindspore::schema::TensorT>();
  input8->nodeType = mindspore::schema::NodeType::NodeType_Parameter;
  input8->format = mindspore::schema::Format_NHWC;
  input8->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input8->dims = {NUM_CLASSES};
  input8->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(input8));
  // tensor 9 - matmul2
  auto input9 = std::make_unique<mindspore::schema::TensorT>();
  input9->nodeType = mindspore::schema::NodeType::NodeType_Parameter;
  input9->format = mindspore::schema::Format_NHWC;
  input9->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input9->dims = {NUM_CLASSES, FEATURE_SIZE};
  input9->offset = -1;
  meta_graph->allTensors.emplace_back(std::move(input9));
  // tensor 10 weights accumulate
  auto input10 = std::make_unique<mindspore::schema::TensorT>();
  input10->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
  input10->format = mindspore::schema::Format_NHWC;
  input10->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input10->dims = {NUM_CLASSES, FEATURE_SIZE};
  input10->offset = -1;
  size_t input10_size = NUM_CLASSES * FEATURE_SIZE * sizeof(float);
  input10->data.resize(input10_size);
  std::fill(input10->data.data(), input10->data.data() + input10_size, 0.f);
  meta_graph->allTensors.emplace_back(std::move(input10));
  // tensor 11 - lr
  {
    auto lr = std::make_unique<mindspore::schema::TensorT>();
    lr->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
    lr->format = mindspore::schema::Format_NHWC;
    lr->dataType = mindspore::TypeId::kNumberTypeFloat32;
    lr->dims = {1};
    lr->offset = -1;
    lr->data.resize(sizeof(float));
    float *data = reinterpret_cast<float *>(lr->data.data());
    *data = 0.01f;
    meta_graph->allTensors.emplace_back(std::move(lr));
  }
  // tensor 12  - momentum
  {
    auto input12 = std::make_unique<mindspore::schema::TensorT>();
    input12->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
    input12->format = mindspore::schema::Format_NHWC;
    input12->dataType = mindspore::TypeId::kNumberTypeFloat32;
    input12->dims = {1};
    input12->offset = -1;
    input12->data.resize(sizeof(float));
    float *data = reinterpret_cast<float *>(input12->data.data());
    *data = 0.f;
    meta_graph->allTensors.emplace_back(std::move(input12));
  }
  // tensor 13 - bias accumulate
  auto input13 = std::make_unique<mindspore::schema::TensorT>();
  input13->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
  input13->format = mindspore::schema::Format_NHWC;
  input13->dataType = mindspore::TypeId::kNumberTypeFloat32;
  input13->dims = {NUM_CLASSES};
  input13->offset = -1;
  size_t input13_size = NUM_CLASSES * sizeof(float);
  input13->data.resize(input13_size);
  std::fill(input13->data.data(), input13->data.data() + input13_size, 0.f);
  meta_graph->allTensors.emplace_back(std::move(input13));

  // tensor 14 - loss
  {
    auto loss14 = std::make_unique<mindspore::schema::TensorT>();
    loss14->nodeType = mindspore::schema::NodeType::NodeType_ValueNode;
    loss14->format = mindspore::schema::Format_NHWC;
    loss14->dataType = mindspore::TypeId::kNumberTypeFloat32;
    loss14->dims = {1};
    loss14->offset = -1;
    loss14->data.resize(sizeof(float));
    float *data = reinterpret_cast<float *>(loss14->data.data());
    *data = 0.0f;
    meta_graph->allTensors.emplace_back(std::move(loss14));
  }

  //================================================================

  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = mindspore::schema::MetaGraph::Pack(builder, meta_graph.get());
  builder.Finish(offset);
  size_t size = builder.GetSize();
  const char *content = reinterpret_cast<char *>(builder.GetBufferPointer());
  std::cout << "build fb size= " << size << "\n";

  auto model = mindspore::lite::Model::Import(content, size);

  meta_graph.reset();
  assert(model != nullptr);
  return model;
}

void EnlargeTensor(std::unique_ptr<struct mindspore::schema::TensorT> &t, int num_of_classes) {
  const int ORIG_NUM_OF_CLASSES = t->dims[0];
  const int FEATURE_SIZE = (t->dims.size() > 1) ? t->dims[1] : 1;

  int classes_to_add = num_of_classes - ORIG_NUM_OF_CLASSES;
  auto data = reinterpret_cast<float *>(t->data.data());

  std::vector<uint8_t> new_data_vec;
  int new_size = num_of_classes * FEATURE_SIZE * sizeof(float);
  new_data_vec.resize(new_size);
  auto new_data = reinterpret_cast<float *>(new_data_vec.data());
#if 0
  for (int f=0; f < FEATURE_SIZE; f++) {
    for (int c = 0; c < ORIG_NUM_OF_CLASSES; c++)
      new_data[f*num_of_classes + c] = data[f*ORIG_NUM_OF_CLASSES + c];
    for (int c = ORIG_NUM_OF_CLASSES; c < num_of_classes; c++)
      new_data[f*num_of_classes + c] = data[f*ORIG_NUM_OF_CLASSES + ORIG_NUM_OF_CLASSES-1];
  }
#else
  memcpy(new_data, data, t->data.size());     // copy original weights
  for (int c = 0; c < classes_to_add; c++) {  // duplicate others to new classes
    int src_base = (ORIG_NUM_OF_CLASSES - 1) * FEATURE_SIZE;
    int dest_base = (ORIG_NUM_OF_CLASSES + c) * FEATURE_SIZE;
    memcpy(&(new_data[dest_base]), &(data[src_base]), FEATURE_SIZE * sizeof(float));
  }
#endif
  if (t->dims.size() > 1)
    t->dims = {num_of_classes, FEATURE_SIZE};
  else
    t->dims = {num_of_classes};

  t->data = new_data_vec;
}

mindspore::lite::Model *TuningAddClasses(const char *original_model, int num_of_classes) {
  // mindspore::lite::Storage storage_util;
  // auto original_graph = storage_util.Load(original_model);
  size_t size;
  auto buf = ReadFile(original_model, &size);
  if (buf == nullptr) {
    MS_LOG(ERROR) << "the file buffer is nullptr";
    return nullptr;
  }

  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (false == mindspore::schema::VerifyMetaGraphBuffer(verify)) {
    MS_LOG(ERROR) << "the buffer is invalid and fail to create meta graph";
    return nullptr;
  }

  auto graphDefT = mindspore::schema::UnPackMetaGraph(buf);
  auto original_graph = graphDefT.release();

  const int ORIG_NUM_OF_CLASSES = original_graph->allTensors[2]->dims[0];
  const int FEATURE_SIZE = original_graph->allTensors[2]->dims[1];
  const int BATCH_SIZE = original_graph->allTensors[0]->dims[0];

  EnlargeTensor(original_graph->allTensors[2], num_of_classes);
  EnlargeTensor(original_graph->allTensors[4], num_of_classes);
  EnlargeTensor(original_graph->allTensors[10], num_of_classes);
  EnlargeTensor(original_graph->allTensors[13], num_of_classes);

  original_graph->allTensors[3]->dims = {BATCH_SIZE, num_of_classes};
  original_graph->allTensors[5]->dims = {BATCH_SIZE, num_of_classes};
  original_graph->allTensors[7]->dims = {BATCH_SIZE, num_of_classes};
  original_graph->allTensors[8]->dims = {num_of_classes};
  original_graph->allTensors[9]->dims = {num_of_classes, FEATURE_SIZE};

  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = mindspore::schema::MetaGraph::Pack(builder, original_graph);
  builder.Finish(offset);
  size = builder.GetSize();
  const char *content = reinterpret_cast<char *>(builder.GetBufferPointer());
  std::cout << "build fb size= " << size << "\n";

  auto model = mindspore::lite::Model::Import(content, size);

  // original_graph.reset();
  assert(model != nullptr);
  return model;
}
