/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "include/inference.h"
#include "include/session.h"
#include "session/session_factory.h"
#ifdef ENABLE_D
#include "session/ascend_session.h"
#else
#include "session/cpu_session.h"
#endif

namespace mindspore::inference {
std::shared_ptr<Session> CreateSession(const std::string &device, uint32_t device_id) {
  auto session = std::make_shared<Session>();

  auto ret = session->Init(device, device_id);
  if (ret != 0) {
    return nullptr;
  }
  return session;
}

FuncGraphPtr LoadModel(const char *model_buf, size_t size, const std::string &device) {
  auto primitive = prim::kPrimScalarAdd;
  FuncGraphPtr fg = std::make_shared<FuncGraph>();
  Parameter param(fg);
  std::vector<AnfNodePtr> params;
  CNode app_1(params, fg);
  params.push_back(NewValueNode(primitive));
  params.push_back(AnfNodePtr(new Parameter(param)));
  CNode app(params, fg);
  return fg;
}

int Session::Init(const std::string &device, uint32_t device_id) {
  std::shared_ptr<session::SessionBasic> session_base;
  session_base = session::SessionFactory::Get().Create(device);
  if (session_base == nullptr) {
    MS_LOG(ERROR) << "Session create failed!, please make sure target device:" << device << " is available.";
    return -1;
  }
  session_base->Init(device_id);

  return 0;
}
FuncGraphPtr LoadModel(const char *model_buf, size_t size, const std::string &device) {
  auto anf_graph = std::make_shared<FuncGraph>();
  std::vector<int> shape = {1, 1, 2, 2};
  auto abstract = std::make_shared<abstract::AbstractTensor>(kFloat32, shape);

  auto original_x_parameter = anf_graph->add_parameter();
  original_x_parameter->set_name("original_x_parameter");
  original_x_parameter->set_abstract(abstract);
  auto original_y_parameter = anf_graph->add_parameter();
  original_y_parameter->set_name("original_y_parameter");
  original_y_parameter->set_abstract(abstract);
  std::vector<AnfNodePtr> add_inputs = {NewValueNode(prim::kPrimTensorAdd), original_x_parameter, original_y_parameter};
  auto original_add = anf_graph->NewCNode(add_inputs);
  original_add->set_abstract(abstract);

  anf_graph->set_return(original_add);

  return anf_graph;
}
uint32_t Session::CompileGraph(const FuncGraphPtr funcGraphPtr) {
  return session_base_->CompileGraph(NOT_NULL(funcGraphPtr));
}

int Session::RunGraph(uint32_t graph_id, const std::vector<tensor::TensorPtr> &inputs, VectorRef *outputs) {
  std::vector<float> z1 = {1.1, 2.1, 3.1, 4.1};

  std::vector<tensor::TensorPtr> inputsT;
  std::vector<tensor::TensorPtr> outputsT;
  std::shared_ptr<Tensor> t1 = std::make_shared<Tensor>(TypeId::kNumberTypeFloat32, std::vector<int>({1, 1, 2, 2}));

  float *data = reinterpret_cast<float *>(t1->data_c(true));

  // Copy data from buffer to tensor's data
  memcpy_s(data, static_cast<size_t>(t1->data().nbytes()), z1.data(), z1.size() * sizeof(float));

  std::shared_ptr<Tensor> t2 = std::make_shared<Tensor>(TypeId::kNumberTypeFloat32, std::vector<int>({1, 1, 2, 2}));

  float *data2 = reinterpret_cast<float *>(t2->data_c(true));

  // Copy data from buffer to tensor's data
  memcpy_s(data2, static_cast<size_t>(t2->data().nbytes()), z1.data(), z1.size() * sizeof(float));
  inputsT.push_back(t1);
  inputsT.push_back(t1);
  std::shared_ptr<Tensor> t3 = std::make_shared<Tensor>(TypeId::kNumberTypeFloat32, std::vector<int>({1, 1, 2, 2}));
  outputsT.push_back(t3);
  session_base_->RunGraph(graph_id, inputs, outputs);
  return 0;
}

}  // namespace mindspore::inference
