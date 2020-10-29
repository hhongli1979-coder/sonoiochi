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
#include <utility>
#include <vector>

#include "tuningUtils.h"
#include "schema/model_generated.h"
#include "include/train_model.h"
#include "include/train_session.h"
#include "include/context.h"
#include "include/errorcode.h"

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

using TrainModel = mindspore::lite::TrainModel;
using mindspore::schema::CNode;
using mindspore::schema::MetaGraph;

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

static void ProvideData(float* new_data, const mindspore::schema::Tensor* orig_t, int num_of_classes) {
  const int ORIG_NUM_OF_CLASSES = orig_t->dims()->operator[](0);
  const int FEATURE_SIZE = (orig_t->dims()->size() > 1) ? orig_t->dims()->operator[](1) : 1;

  int classes_to_add = num_of_classes - ORIG_NUM_OF_CLASSES;
  auto data = reinterpret_cast<const float *>(orig_t->data()->data());

  int new_size = num_of_classes * FEATURE_SIZE * sizeof(float);

  memcpy(new_data, data, orig_t->data()->size());     // copy original weights
  for (int c = 0; c < classes_to_add; c++) {  // duplicate others to new classes
    int src_base = (ORIG_NUM_OF_CLASSES - 1) * FEATURE_SIZE;
    int dest_base = (ORIG_NUM_OF_CLASSES + c) * FEATURE_SIZE;
    memcpy(&(new_data[dest_base]), &(data[src_base]), FEATURE_SIZE * sizeof(float));
  }
}

static TrainModel *BuildTuningModel(int feature_dim, 
		                    int num_classes, 
				    int batch_size,  
				    const mindspore::schema::MetaGraph* original_graph) {
  const int BATCH_SIZE = batch_size;
  const int NUM_CLASSES = num_classes;
  const int FEATURE_SIZE = feature_dim;
  flatbuffers::FlatBufferBuilder fbb(1024);

  // define nodes
  std::vector<flatbuffers::Offset<CNode>> nodes;

  // ReLU 
  {
    const std::vector<uint32_t> input({0});
    const std::vector<uint32_t> output({1});
    auto val_offset = mindspore::schema::CreateActivation(fbb,  mindspore::schema::ActivationType_RELU);
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_Activation, val_offset.o);
    auto relu_node = CreateCNodeDirect(fbb,
                                       "ReLU",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(relu_node);
  }

  // MatMul
  {
    const std::vector<uint32_t> input({1,2});
    const std::vector<uint32_t> output({3});
    auto val_offset = mindspore::schema::CreateMatMul(fbb,  
		                                      false,  // broadcast
						      false,  // transposeA
						      true);  // transposeB
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_MatMul, val_offset.o);
    auto matmul_node = CreateCNodeDirect(fbb,
                                       "MatMul1",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(matmul_node);
  }

  // BiasAdd
  {
    const std::vector<uint32_t> input({3,4});
    const std::vector<uint32_t> output({5});
    const std::vector<int32_t> axis({0});
    auto val_offset = mindspore::schema::CreateBiasAddDirect(fbb, &axis);
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_BiasAdd, val_offset.o);
    auto bias_node = CreateCNodeDirect(fbb,
                                       "BiasAdd",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(bias_node);
  }

  // SoftmaxCrossEntropy
  {
    const std::vector<uint32_t> input({5,6});
    const std::vector<uint32_t> output({14,7});
    const std::vector<int32_t> axis({0});
    auto val_offset = mindspore::schema::CreateSoftmaxCrossEntropyDirect(fbb, &axis);
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_SoftmaxCrossEntropy, val_offset.o);
    auto sce_node = CreateCNodeDirect(fbb,
                                       "SoftmaxCrossEntropy",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(sce_node);
  }

  // BiasGrad
  {
    const std::vector<uint32_t> input({7});
    const std::vector<uint32_t> output({8});
    const std::vector<int32_t> axis({0});
    auto val_offset = mindspore::schema::CreateBiasGradDirect(fbb, &axis);
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_BiasGrad, val_offset.o);
    auto bias_grad = CreateCNodeDirect(fbb,
                                       "BiasGrad",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(bias_grad);
  }

  // MatMul Grad
  {
    const std::vector<uint32_t> input({7,1});
    const std::vector<uint32_t> output({9});
    auto val_offset = mindspore::schema::CreateMatMul(fbb,  
		                                      false,  // broadcast
						      true,   // transposeA
						      false); // transposeB
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_MatMul, val_offset.o);
    auto matmul_node = CreateCNodeDirect(fbb,
                                       "MatMul2",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(matmul_node);
  }

  // MatMul Apply Momentum
  {
    const std::vector<uint32_t> input({2, 10, 11, 9, 12});
    const std::vector<uint32_t> output;
    auto val_offset = mindspore::schema::CreateApplyMomentum(fbb);
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_ApplyMomentum, val_offset.o);
    auto momentum_node = CreateCNodeDirect(fbb,
                                       "Momentum_MatMul",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(momentum_node);
  }

  // Bias Apply Momentum
  {
    const std::vector<uint32_t> input({4, 13, 11, 8, 12});
    const std::vector<uint32_t> output;
    auto val_offset = mindspore::schema::CreateApplyMomentum(fbb);
    auto prim = mindspore::schema::CreatePrimitive(fbb, mindspore::schema::PrimitiveType_ApplyMomentum, val_offset.o);
    auto momentum_node = CreateCNodeDirect(fbb,
                                       "Momentum_Bias",
                                       mindspore::schema::NodeType_CNode,
				       prim,
				       &input,
				       &output);
    nodes.push_back(momentum_node);
  }

  // define all_tensors
  std::vector<flatbuffers::Offset<mindspore::schema::Tensor>> all_tensors;

  // tensor 0 - inputs
  {
    const std::vector<int> input0_dims({BATCH_SIZE, FEATURE_SIZE});
    auto input0 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &input0_dims, 
			 mindspore::schema::Format_NHWC,
                         0,         // refCount
                         0,         // offset
                         nullptr);  // data const std::vector<uint8_t> *data = nullptr,
    all_tensors.push_back(input0);
  }

  // tensor 1 - relu output
  {
    const std::vector<int> relu_out_dims({BATCH_SIZE, FEATURE_SIZE});
    auto relu_out1 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_Parameter, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &relu_out_dims, 
			 mindspore::schema::Format_NHWC,
                         0,         // refCount
                         0,         // offset
                         nullptr);  // data const std::vector<uint8_t> *data = nullptr,
    all_tensors.push_back(relu_out1);
  }

  // tensor 2 - matmul weights
  {
    const std::vector<int> matmul_weights_dims({NUM_CLASSES, FEATURE_SIZE});
    float data[NUM_CLASSES * FEATURE_SIZE];
    if (original_graph == nullptr) {
      for (int i = 0; i < NUM_CLASSES * FEATURE_SIZE; i++) {
        data[i] = (static_cast<float>(rand()) / RAND_MAX - 0.5) * 2.0;
      }
    } else {
      ProvideData(data, original_graph->allTensors()->GetAs<mindspore::schema::Tensor>(2), NUM_CLASSES);
    }
    std::vector<uint8_t> tensor_data(NUM_CLASSES * FEATURE_SIZE * sizeof(float));
    for (int i = 0; i < NUM_CLASSES * FEATURE_SIZE * sizeof(float); i++) {
      tensor_data[i] = (reinterpret_cast<uint8_t *>(data))[i];
    }
    auto matmul_weights2 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode,
			 mindspore::TypeId::kNumberTypeFloat32,
                         &matmul_weights_dims, 
			 mindspore::schema::Format_KHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_data);
    all_tensors.push_back(matmul_weights2);
  }
  // tensor 3 - matmul_out
  {
    const std::vector<int> matmul_out_dims({BATCH_SIZE, NUM_CLASSES});
    auto matmul_out3 =
      CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_Parameter, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &matmul_out_dims, 
			 mindspore::schema::Format_NHWC,
                         0,         // refCount
                         0,         // offset
                         nullptr);  // data const std::vector<uint8_t> *data = nullptr,
    all_tensors.push_back(matmul_out3);
  }
  // tensor 4 - bias weights
  {
    const std::vector<int> bias_weights_dims({NUM_CLASSES});
    float b_data[NUM_CLASSES];
    if (original_graph == nullptr) {
      for (int i = 0; i < NUM_CLASSES; i++) {
        b_data[i] = (static_cast<float>(rand()) / RAND_MAX - 0.5) * 2.0;
      }
    } else {
      ProvideData(b_data, original_graph->allTensors()->GetAs<mindspore::schema::Tensor>(4), NUM_CLASSES);
    }

    std::vector<uint8_t> tensor_b_data(NUM_CLASSES * sizeof(float));
    for (int i = 0; i < NUM_CLASSES * sizeof(float); i++) {
      tensor_b_data[i] = (reinterpret_cast<uint8_t *>(b_data))[i];
    }
    auto bias_weights4 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &bias_weights_dims, 
			 mindspore::schema::Format_KHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_b_data);
    all_tensors.push_back(bias_weights4);
  }

  // tensor 5 - bias_out
  {
    const std::vector<int> bias_out_dims({BATCH_SIZE, NUM_CLASSES});
    auto bias_out5 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_Parameter, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &bias_out_dims, 
			 mindspore::schema::Format_NHWC,
                         0,         // refCount
                         0,         // offset
                         nullptr);  // data const std::vector<uint8_t> *data = nullptr,
    all_tensors.push_back(bias_out5);
  }

  // tensor 6 - Label
  {
    const std::vector<int> label_dims({BATCH_SIZE, NUM_CLASSES});
    float data[NUM_CLASSES];
    for (int i = 0; i < NUM_CLASSES; i++) {
      data[i] = 0.0;
    }
    std::vector<uint8_t> tensor_data(BATCH_SIZE * NUM_CLASSES * sizeof(float));
    for (int i = 0; i < NUM_CLASSES * sizeof(float); i++) {
      tensor_data[i] = (reinterpret_cast<uint8_t *>(data))[i];
    }
    auto labels6 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &label_dims, 
			 mindspore::schema::Format_NHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_data);
    all_tensors.push_back(labels6);
  }

  // tensor 7 - Softmaxentropy
  {
    const std::vector<int> sm_grads({BATCH_SIZE, NUM_CLASSES});
    auto sm_grads7 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_Parameter, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &sm_grads, 
			 mindspore::schema::Format_NHWC,
                         0,         // refCount
                         0,         // offset
                         nullptr);  // data const std::vector<uint8_t> *data = nullptr,
    all_tensors.push_back(sm_grads7);
  }

  // tensor 8 - biasGrad
  {
    const std::vector<int> bias_grads_dims({NUM_CLASSES});
    auto bias_grads8 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_Parameter, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &bias_grads_dims, 
			 mindspore::schema::Format_NHWC,
                         0,         // refCount
                         0,         // offset
                         nullptr);  // data const std::vector<uint8_t> *data = nullptr,
    all_tensors.push_back(bias_grads8);
  }
  
  // tensor 9 - matmul2
  {
    const std::vector<int> matmul_grad_dims({NUM_CLASSES, FEATURE_SIZE});
    auto matmul_grad9 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_Parameter, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &matmul_grad_dims, 
			 mindspore::schema::Format_NHWC,
                         0,         // refCount
                         0,         // offset
                         nullptr);  // data const std::vector<uint8_t> *data = nullptr,
    all_tensors.push_back(matmul_grad9);
  }
  
  // tensor 10 weights accumulate
  {
    const std::vector<int> weights_dims({NUM_CLASSES, FEATURE_SIZE});
    float data[NUM_CLASSES * FEATURE_SIZE];
    if (original_graph == nullptr) {
      for (int i = 0; i < NUM_CLASSES * FEATURE_SIZE; i++) {
        data[i] = 0.0;
      }
    } else {
      ProvideData(data, original_graph->allTensors()->GetAs<mindspore::schema::Tensor>(10), NUM_CLASSES);
    }

    std::vector<uint8_t> tensor_data(NUM_CLASSES * FEATURE_SIZE * sizeof(float));
    for (int i = 0; i < NUM_CLASSES * FEATURE_SIZE * sizeof(float); i++) {
      tensor_data[i] = (reinterpret_cast<uint8_t *>(data))[i];
    }
    auto weights10 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &weights_dims, 
			 mindspore::schema::Format_NHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_data);
    all_tensors.push_back(weights10);
  }

  // tensor 11 - lr
  {
    const std::vector<int> lr_dims({1});
    float data[1];
    data[0] = 0.01f;
    std::vector<uint8_t> tensor_data(1 * sizeof(float));
    for (int i = 0; i < 1 * sizeof(float); i++) {
      tensor_data[i] = (reinterpret_cast<uint8_t *>(data))[i];
    }
    auto lr11 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &lr_dims, 
			 mindspore::schema::Format_NHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_data);
    all_tensors.push_back(lr11);
  }
  
  // tensor 12  - momentum
  {
    const std::vector<int> momentum_dims({1});
    float data[1];
    data[0] = 0.0f;
    std::vector<uint8_t> tensor_data(1 * sizeof(float));
    for (int i = 0; i < 1 * sizeof(float); i++) {
      tensor_data[i] = (reinterpret_cast<uint8_t *>(data))[i];
    }
    auto momentum12 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &momentum_dims, 
			 mindspore::schema::Format_NHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_data);
    all_tensors.push_back(momentum12);
  }
  
  // tensor 13 - bias accumulate
  {
    const std::vector<int> bias_dims({NUM_CLASSES});
    float data[NUM_CLASSES];
    if (original_graph == nullptr) {
      for (int i = 0; i < NUM_CLASSES; i++) {
        data[i] = 0.0;
      }
    } else {
      ProvideData(data, original_graph->allTensors()->GetAs<mindspore::schema::Tensor>(13), NUM_CLASSES);
    }
    std::vector<uint8_t> tensor_data(NUM_CLASSES * sizeof(float));
    for (int i = 0; i < NUM_CLASSES * sizeof(float); i++) {
      tensor_data[i] = (reinterpret_cast<uint8_t *>(data))[i];
    }
    auto bias13 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &bias_dims, 
			 mindspore::schema::Format_NHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_data);
    all_tensors.push_back(bias13);
  }

  // tensor 14 - loss
  {
    const std::vector<int> loss_dims({1});
    float data[1];
    data[0] = 0.0f;
    std::vector<uint8_t> tensor_data(1 * sizeof(float));
    for (int i = 0; i < 1 * sizeof(float); i++) {
      tensor_data[i] = (reinterpret_cast<uint8_t *>(data))[i];
    }
    auto loss14 = CreateTensorDirect(fbb, 
		         mindspore::schema::NodeType::NodeType_ValueNode, 
			 mindspore::TypeId::kNumberTypeFloat32,
                         &loss_dims, 
			 mindspore::schema::Format_NHWC,
                         0,  // refCount
                         0,  // offset
                         &tensor_data);
    all_tensors.push_back(loss14);
  }

  const std::vector<unsigned int> model_inputs({0, 6});
  const std::vector<unsigned int> model_outputs({5, 14});
  const int NUM_OF_OUTPUTS = 2;
  auto meta_graph = CreateMetaGraphDirect(fbb, 
		                          "TuningModel",
		                          "0.0",
		                          0,  // fmkType
					  &model_inputs,
					  &model_outputs,
					  0,  // mempoolSize
                                          &nodes,
                                          &all_tensors);

  fbb.Finish(meta_graph);
  size_t size = fbb.GetSize();
  const char *content = reinterpret_cast<char *>(fbb.GetBufferPointer());

  printf("model size is %ld\n", size);
  auto model = mindspore::lite::TrainModel::Import(content, size);

  assert(model != nullptr);
  return model;
}

mindspore::tensor::MSTensor *SearchOutputsForSize(mindspore::session::TrainSession *session, size_t size) {
  auto outputs = session->GetOutputs(); 
  for (auto it = outputs.begin(); it != outputs.end(); ++it) {
    if (it->second->ElementsNum() == size) return it->second;
  }
  return nullptr;
}


mindspore::lite::TrainModel *TuningModelAddClasses(const char *original_model, int num_of_classes) {
  size_t size;
  auto buf = ReadFile(original_model, &size);
  if (buf == nullptr) {
    std::cout<< "the file buffer is nullptr";
    return nullptr;
  }

  flatbuffers::Verifier verify((const uint8_t *)buf, size);
  if (false == mindspore::schema::VerifyMetaGraphBuffer(verify)) {
    std::cout << "the buffer is invalid and fail to create meta graph";
    return nullptr;
  }

  auto original_graph = mindspore::schema::GetMetaGraph(buf);

  const int FEATURE_SIZE = original_graph->allTensors()->GetAs<mindspore::schema::Tensor>(0)->dims()->operator[](1);
  const int BATCH_SIZE = original_graph->allTensors()->GetAs<mindspore::schema::Tensor>(0)->dims()->operator[](0);
  return BuildTuningModel(FEATURE_SIZE, num_of_classes, BATCH_SIZE,  original_graph);
}


TrainModel *CreateTuningModel(int feature_dim, int num_classes, int batch_size) {
  return BuildTuningModel(feature_dim, num_classes, batch_size,  nullptr);
}


int LoadTuningTrainData(mindspore::session::TrainSession* session,
             const std::vector<std::pair<float*, std::string>> &training_data,
             std::map<std::string, unsigned int>* label2id) {
  // make sure all labels exist in label2id map
  for (auto it = training_data.begin(); it != training_data.end(); ++it) {
    if (label2id->find(it->second) == label2id->end()) {
      label2id->insert(std::pair<std::string,unsigned int>(it->second,label2id->size()));
    }
  }

  auto inputs = session->GetInputs();
  float* data = reinterpret_cast<float *>(inputs.at(0)->MutableData());
  int data_size = inputs.at(0)->shape()[1];
  int batch_size = inputs.at(1)->shape()[0];
  int num_of_classes = inputs.at(1)->shape()[1];
  float* labels = reinterpret_cast<float *>(inputs.at(1)->MutableData());

  std::fill(labels, labels + inputs.at(1)->ElementsNum(), 0.0);
  if (batch_size != training_data.size()) {
    std::cout << "Error -- size of training data (" << training_data.size() << ") does not match model batch size (" << batch_size << ")" << std::endl;
    return -1;
  }
  for (int i = 0; i < batch_size; i++) {
    unsigned int label_id = label2id->operator[]((training_data[i]).second);
    if (label_id >= num_of_classes) {
      std::cout << "Error -- label_id (" << label_id << ") of class " << training_data[i].second << " is larger than number of classes in Model (" << num_of_classes << ")" << std::endl;
      return -1;
    }
    labels[i * num_of_classes + label_id] = 1.0;
    memcpy(data + i * data_size, (training_data[i]).first, data_size);
  }
  return 0;
}

int LoadTuningTestData(mindspore::session::TrainSession* session, const std::vector<float*> &testing_data) {
  auto inputs = session->GetInputs();
  float* data = reinterpret_cast<float *>(inputs.at(0)->MutableData());
  int batch_size = inputs.at(0)->shape()[0];
  int data_size = inputs.at(0)->shape()[1];
  if (batch_size != testing_data.size()) {
    std::cout << "Error -- size of testing data (" << testing_data.size() << ") does not match model batch size (" << batch_size << ")" << std::endl;
    return -1;
  }
  for (int i = 0; i < batch_size; i++) {
    memcpy(data + i * data_size, testing_data[i], data_size);
  }
  return 0;
}


float GetTuningLoss(mindspore::session::TrainSession* session) {
  auto outputs = session->GetOutputs();
  assert (outputs.size() >= 1);
  auto outputsv = outputs["14"];
  assert(outputsv != nullptr);
  auto losses = reinterpret_cast<float *>(outputsv->MutableData());
  return losses[0];
}


std::vector<std::string> GetTuningApproximatedLabels(mindspore::session::TrainSession* session, std::map<std::string,unsigned int>* label2id) {
  auto outputs = session->GetOutputs();
  assert (outputs.size() > 1);
  auto outputsv = outputs["5"];
  assert(outputsv != nullptr);
  auto scores = reinterpret_cast<float *>(outputsv->MutableData());
  int batch_size = outputsv->shape()[0];
  int num_of_classes = outputsv->shape()[1];
  std::vector<std::string> approximated_labels;

  for (int b = 0; b < batch_size; b++) {
    unsigned int max_idx = 0;
    float max_score = scores[num_of_classes * b];
    for (int c = 0; c < num_of_classes; c++) {
      if (scores[num_of_classes * b + c] > max_score) {
        max_score = scores[num_of_classes * b + c];
        max_idx = c;
      }
    }
    for (auto it = label2id->begin(); it != label2id->end(); ++it) {
      if (it->second == max_idx) {
        approximated_labels.push_back(it->first);
	break;
      }
    }
  }
  if (approximated_labels.size() != batch_size) {
    std::vector<std::string> zeroed_vec;
    return zeroed_vec;
  }

  return approximated_labels;
}

