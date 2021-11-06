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

#include <fstream>
#include "tools/converter/quantizer/debug_info_manager.h"
#include "src/common/log_adapter.h"
#include "include/errorcode.h"

namespace mindspore::lite {
std::string DebugInfoManager::ParseInOutTensorToString(InOutFlag in_out_flag) {
  switch (in_out_flag) {
    case INPUT:
      return "Input";
    case OUTPUT:
      return "Output";
  }
  return "ERROR";
}

std::string DebugInfoManager::ParseQuantDataTypeToString(QuantDataType quant_data_type) {
  switch (quant_data_type) {
    case ORIGIN:
      return "Origin";
    case DEQUANT:
      return "Dequant";
  }
  return "ERROR";
}

void DebugInfoManager::PrintInfo(const QuantDebugInfo &info) {
  std::cout << info.node_name << ",";
  std::cout << info.node_type << ",";
  std::cout << info.tensor_name << ",";
  std::cout << ParseInOutTensorToString(info.in_out_flag) << ",";
  std::cout << ParseQuantDataTypeToString(info.quant_data_type) << ",";
  std::cout << info.min << ",";
  std::cout << info.quartile1 << ",";
  std::cout << info.median << ",";
  std::cout << info.quartile3 << ",";
  std::cout << info.max << ",";
  std::cout << info.mean << ",";
  std::cout << info.var << ",";
  std::cout << info.sparsity << ",";
  std::cout << info.clip << ",";
  std::cout << info.cos_similarity << ",";
  std::cout << std::endl;
}

void DebugInfoManager::PrintInfo() {
  std::cout << "NodeName,NodeType,TensorName,InOutFlag,QuantDataType,Min,Q1,Median,Q3,Max,Mean,Var,Sparse,Clip,"
               "CosineSimilarity,\n";
  for (size_t i = 0; i < origin_info_.size(); ++i) {
    auto origin_info = origin_info_.at(i);
    auto compared_info = compared_info_.at(i);
    PrintInfo(origin_info);
    PrintInfo(compared_info);
  }
}

void DebugInfoManager::SaveInfo(std::ofstream &out_file, const QuantDebugInfo &info) {
  out_file << info.node_name << ",";
  out_file << info.node_type << ",";
  out_file << info.tensor_name << ",";
  out_file << ParseInOutTensorToString(info.in_out_flag) << ",";
  out_file << ParseQuantDataTypeToString(info.quant_data_type) << ",";
  out_file << info.min << ",";
  out_file << info.quartile1 << ",";
  out_file << info.median << ",";
  out_file << info.quartile3 << ",";
  out_file << info.max << ",";
  out_file << info.mean << ",";
  out_file << info.var << ",";
  out_file << info.sparsity << ",";
  out_file << info.clip << ",";
  out_file << info.cos_similarity << ",";
  out_file << "\n";
}

int DebugInfoManager::SaveInfo(const std::string &file_path) {
  std::ofstream out_file;
  out_file.open(file_path, std::ios::out);
  if (!out_file.is_open()) {
    MS_LOG(ERROR) << "file open failed";
    return RET_ERROR;
  }
  out_file << "NodeName,NodeType,TensorName,InOutFlag,Quant,Min,Q1,Median,Q3,Max,Mean,Var,Sparse,Clip,"
              "CosineSimilarity,\n";
  for (size_t i = 0; i < origin_info_.size(); ++i) {
    auto origin_info = origin_info_.at(i);
    auto compared_info = compared_info_.at(i);
    SaveInfo(out_file, origin_info);
    SaveInfo(out_file, compared_info);
  }
  out_file.close();
  return RET_OK;
}

int DebugInfoManager::InsertDebugInfo(const mindspore::CallBackParam &call_back_param, OpParameter *op_parameter,
                               bool is_input, int tensor_index, mindspore::lite::Tensor *origin_tensor,
                               mindspore::lite::Tensor *compared_tensor) {
  CHECK_NULL_RETURN(op_parameter);
  CHECK_NULL_RETURN(origin_tensor);
  CHECK_NULL_RETURN(compared_tensor);
  if (origin_tensor->ElementsNum() != compared_tensor->ElementsNum()) {
    MS_LOG(ERROR) << " origin_tensor ElementsNum != compared_tensor ElementsNum";
    return RET_ERROR;
  }
  QuantDebugInfo origin_debug_info;
  QuantDebugInfo compared_debug_info;
  origin_debug_info.node_name = call_back_param.node_name;
  compared_debug_info.node_name = call_back_param.node_name;
  origin_debug_info.node_type = call_back_param.node_type;
  compared_debug_info.node_type = call_back_param.node_type;
  origin_debug_info.tensor_name = origin_tensor->tensor_name();
  compared_debug_info.tensor_name = compared_tensor->tensor_name();
  origin_debug_info.in_out_flag = is_input ? INPUT : OUTPUT;
  compared_debug_info.in_out_flag = is_input ? INPUT : OUTPUT;

  if (compared_tensor->data_type() == mindspore::kNumberTypeInt8) {
    // TODO 抽象函数
    origin_debug_info.quant_data_type = DEQUANT;
    auto preferred_dim =
      mindspore::lite::WeightDecoder::GetPreferredDim(op_parameter, tensor_index, compared_tensor->shape());
    // TODO 判断多种 数据类型 fp16
    auto dequant_data = mindspore::lite::WeightDecoder::DequantData<int8_t, float>(compared_tensor, preferred_dim);
    std::vector<float> dequant_tensor_data(dequant_data, dequant_data + compared_tensor->ElementsNum());
    GetStatByTensor(dequant_tensor_data, &compared_debug_info);
    compared_debug_info.clip = mindposre::lite::GetClipRate(
      compared_tensor->quant_params(), tensor_index, dequant_tensor_data, compared_tensor->shape(), preferred_dim);
    compared_debug_info.cos_similarity = mindposre::lite::CosSimilarity(
      static_cast<const float *>(origin_tensor->data()), static_cast<const float *>(dequant_tensor_data.data()),
      dequant_tensor_data.size());
  } else {
    // TODO 抽象函数 判断多种数据类型
    std::vector<float> tensor_data_vector(
      static_cast<float *>(compared_tensor->data()),
      static_cast<float *>(compared_tensor->data()) + compared_tensor->ElementsNum());
    GetStatByTensor(tensor_data_vector, &compared_debug_info);
    origin_debug_info.quant_data_type = ORIGIN;
    compared_debug_info.clip = 0;
    compared_debug_info.cos_similarity =
      mindposre::lite::CosSimilarity(static_cast<const float *>(origin_tensor->data()),
                                     static_cast<const float *>(compared_tensor->data()), origin_tensor->ElementsNum());
  }

  origin_debug_info.cos_similarity = 1;
  origin_info_.push_back(origin_debug_info);
  compared_info_.push_back(compared_debug_info);
  return 0;
}
}  // namespace mindspore::lite
