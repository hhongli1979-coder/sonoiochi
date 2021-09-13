/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <include/errorcode.h>
#include "infer_helper.h"
#include "tools/converter/quantizer/quantize_util.h"
#include <algorithm>
namespace mindspore {
namespace opt {
STATUS InferHelper::Infer() {
//  std::this_thread::sleep_for(std::chrono::milliseconds(kMillisecondsBase * 100));
  // callback and send message to calculator
  if (func_graph_ == nullptr) {
    MS_LOG(ERROR) << "func graph is invalid.";
    return lite::RET_ERROR;
  }
  // TODO use new api of model, tmp use session
  // teacher only prepare once
  lite::quant::SessionModel sm = lite::quant::CreateSessionByFuncGraph(func_graph_, *flags_, 1);
  MS_LOG(ERROR) << "run student infer helper" << std::endl;

  if (sm.session == nullptr || sm.model == nullptr) {
    MS_LOG(ERROR) << "CreateSessionByFuncGraph failed.";
    return lite::RET_ERROR;
  }
  std::vector<mindspore::tensor::MSTensor *> inputs = sm.session->GetInputs();

//  std::vector<std::vector<int>> new_inputs_dims;
//  for (auto &input: inputs) {
//    std::vector<int> one_dim = input->shape();
//    // default batch size is first dim
//    one_dim[0] = static_cast<int>(post_sparsify_config_.batch_count_);
//    new_inputs_dims.push_back(one_dim);
//    // TODO resize fast or infer shape fast?
//  }

//  auto ret = sm.session->Resize(sm.session->GetInputs(), new_inputs_dims);
//  if (ret != RET_OK) {
//    MS_LOG(ERROR) << "Input tensor resize failed.";
//    sm.model->Free();
//    return ret;
//  }

  // memcpy from memory_helper_.inputs_data_ to tensor data
  for (auto &input: inputs) {
    void *tensor_data = input->MutableData();
    if (tensor_data == nullptr) {
      MS_LOG(ERROR) << "tensor_data is invalid null for " << input->tensor_name();
      return lite::RET_ERROR;
    }
    memcpy(tensor_data, memory_helper_.inputs_data_[input->tensor_name()], input->Size());
  }

  std::unordered_map<std::string, sparsify_nodes> &sparsify_nodes =
    (sender_ == kStudent) ? memory_helper_.student_sparsify_nodes_ : memory_helper_.teacher_sparsify_nodes_;

  auto beforeCallBack = [&](const std::vector<mindspore::tensor::MSTensor *> &beforeInputs,
                            const std::vector<mindspore::tensor::MSTensor *> &beforeOutputs,
                            const CallBackParam &callParam) -> bool {
    if (sparsify_nodes.find(callParam.node_name) == sparsify_nodes.end()) {
      return true;
    }

    auto tensor_in = beforeInputs[0];
    auto shape_in = tensor_in->shape();
    sparsify_nodes[callParam.node_name].inter_input_shape = tensor_in->shape();
    auto tensor_data_in = static_cast<const float *>(tensor_in->data());
    auto in_length = std::accumulate(shape_in.begin(), shape_in.end(), 1, std::multiplies<int>());
    for (int i = 0; i < in_length; ++i)  {
      sparsify_nodes[callParam.node_name].inter_input.push_back(tensor_data_in[i]);
    }

    return true;
  };

  auto afterCallBack = [&](const std::vector<mindspore::tensor::MSTensor *> &afterInputs,
                                     const std::vector<mindspore::tensor::MSTensor *> &afterOutputs,
                                     const CallBackParam &callParam) -> bool {
    if (sparsify_nodes.find(callParam.node_name) == sparsify_nodes.end()) {
      return true;
    }

    auto tensor_out = afterOutputs[0];
    auto shape_out = tensor_out->shape();
    sparsify_nodes[callParam.node_name].inter_output_shape = tensor_out->shape();
    auto tensor_data_out = static_cast<const float *>(tensor_out->data());
    auto out_length = std::accumulate(shape_out.begin(), shape_out.end(), 1, std::multiplies<int64_t>());
    for (int i = 0; i < out_length; ++i) {
      sparsify_nodes[callParam.node_name].inter_output.push_back(tensor_data_out[i]);
    }

    return true;
  };

  auto status = sm.session->RunGraph(beforeCallBack, afterCallBack);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "run model failed!";
    return RET_ERROR;
  }

  return lite::RET_OK;
}
}  // namespace opt
}  // namespace mindspore