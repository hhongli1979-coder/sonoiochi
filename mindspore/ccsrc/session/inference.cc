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

#include "include/inference.h"
#include "session/inference_common.h"
#include "session/session_factory.h"
#include "tools/lite/common/file_utils.h"
#include "utils/load_onnx/anf_converter.h"
#include "utils/base_ref.h"
#include "kernel/oplib/oplib.h"
#include "operator/ops.h"
#ifdef ENABLE_D
#include "session/ascend_session.h"
#else
#include "session/cpu_session.h"
#endif

namespace py = pybind11;
namespace mindspore::inference {
void RegAllOp() {
  static bool Initialized = false;
  if (Initialized) {
    return;
  }
  Initialized = true;
  size_t size;
  auto buf = ReadFile("ops.json", &size);
  auto cur = buf;
  while (size > 0) {
    size_t opJsonSize = *(size_t *)cur;
    if (size < opJsonSize + sizeof(size_t)) {
      delete[] buf;
      return;
    }
    cur = cur + sizeof(size_t);
    size -= sizeof(size_t) + opJsonSize;
    mindspore::kernel::OpLib oplib;
    oplib.RegOp(std::string(cur, opJsonSize), "");
    cur += opJsonSize;
  }
  delete[] buf;
  return;
}

int Session::Init(const std::string &device, uint32_t device_id) {
  session_base_ = session::SessionFactory::Get().Create(device);
  if (session_base_ == nullptr) {
    MS_LOG(ERROR) << "Session create failed!, please make sure target device:" << device << " is available.";
    return -1;
  }
  session_base_->Init(device_id);
  return 0;
}

uint32_t Session::CompileGraph(const FuncGraphPtr funcGraphPtr) {
  MS_ASSERT(session_base_ != nullptr);
  return session_base_->CompileGraph(NOT_NULL(funcGraphPtr));
}

MultiTensor Session::RunGraph(uint32_t graph_id, const std::vector<std::shared_ptr<tensor::MSTensor>> &inputs) {
  std::vector<tensor::TensorPtr> inTensors;
  for (auto input : inputs) {
    inTensors.emplace_back(input->tensor_impl());
  }
  VectorRef outputs;
  session_base_->RunGraph(graph_id, inTensors, &outputs);

  return TransformVectorRefToMultiTensor(outputs);
}

FuncGraphPtr LoadModel(const char *model_buf, size_t size, const std::string &device) {
  RegAllOp();
  Py_Initialize();
  auto anf_graph = std::make_shared<FuncGraph>();
  anf_graph = minnie::AnfConverter::RunAnfConverter(model_buf, size);
  return anf_graph;
}

std::shared_ptr<Session> CreateSession(const std::string &device, uint32_t device_id) {
  auto session = std::make_shared<Session>();
  auto ret = session->Init(device, device_id);
  if (ret != 0) {
    return nullptr;
  }
  return session;
}
}  // namespace mindspore::inference
