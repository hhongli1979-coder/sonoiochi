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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_COMMON_UTILS_H
#define MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_COMMON_UTILS_H

#include <unordered_map>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include "google/protobuf/message.h"
#include "include/errorcode.h"
#include "utils/log_adapter.h"
#include "ir/anf.h"
#include "api/ir/func_graph.h"
#include "model_parser_registry.h"
#include "ops/op_utils.h"
#include "utils/check_convert_utils.h"
#include "ops/primitive_c.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::STATUS;

namespace mindspore::lite {
using PrimitiveCPtr = std::shared_ptr<mindspore::ops::PrimitiveC>;
}
namespace nnie {
constexpr int kInputIndexTwo = 2;
constexpr int kInputIndexThree = 3;
constexpr size_t kInputSizeFour = 4;
const std::vector<int> kNH2NC = {0, 3, 1, 2};
const std::vector<int> kNC2NH = {0, 2, 3, 1};
enum FormatTransNodeType { kNCHW2NHWC, kNHWC2NCHW, kNONE };
struct TransTypePair {
  FormatTransNodeType pre_;
  FormatTransNodeType post_;
  TransTypePair() : pre_(kNONE), post_(kNONE) {}
};
enum FmkType {
  FmkType_TF = 0,
  FmkType_CAFFE = 1,
  FmkType_ONNX = 2,
  FmkType_MS = 3,
  FmkType_TFLITE = 4,
  FmkType_ONNX_LOW_VERSION = 5
};
std::vector<std::string> GetStrFromWkConfigFile(const std::string &file, const std::string &key);
std::vector<std::map<std::string, std::string>> GetImageListFromWKConfigFile(const std::string &file);
std::shared_ptr<std::vector<char>> ReadWkFile(const std::string &file);

STATUS DeleteWkFile(const std::string &file);

STATUS GetPrimitiveType(const mindspore::AnfNodePtr &node, std::string *name);
std::string GetAbsolutePathFromReferPath(const std::string &relative_path, const std::string &refer);

STATUS GetShapeVectorFromParameter(const mindspore::AnfNodePtr &weight, ShapeVector *shape_vector);

std::vector<std::vector<int64_t>> DecodeShapeFromString(const std::string &encode_str);

std::vector<int> CastToInt(const mindspore::ValuePtr &value);

size_t GetTupleGetItemOutIndex(const mindspore::CNodePtr &tuple_get_item);

STATUS GetShapeVectorFromCNode(const mindspore::CNodePtr &cnode, std::vector<int64_t> *shape_vector);

std::string RealPath(const char *path);

STATUS ValidateFileStr(const std::string &modelFile, const std::string &fileType);

bool ReadProtoFromCodedInputStream(google::protobuf::io::CodedInputStream *coded_stream,
                                   google::protobuf::Message *proto);

STATUS ReadProtoFromText(const char *file, google::protobuf::Message *message);

STATUS ReadProtoFromBinaryFile(const char *file, google::protobuf::Message *message);

bool CheckInputs(const mindspore::CNodePtr &cnode);

bool CheckPrimitiveType(const mindspore::AnfNodePtr &node, const mindspore::PrimitivePtr &primitive_type);

mindspore::tensor::TensorPtr CreateTensorInfo(const void *data, size_t data_size, const std::vector<int64_t> &shape,
                                              mindspore::TypeId data_type);

mindspore::AbstractBasePtr CreateTensorAbstract(const std::vector<int64_t> &shape, mindspore::TypeId data_type);

int InitParameterFromTensorInfo(const mindspore::ParameterPtr &param_node,
                                const mindspore::tensor::TensorPtr &tensor_info);

mindspore::abstract::AbstractBasePtr GetCNodeInputAbstract(const mindspore::CNodePtr &cnode, size_t index);

STATUS GetTransposePerm(const mindspore::CNodePtr &cnode, std::vector<int> *perm);

mindspore::ParameterPtr BuildIntValueParameterNode(const mindspore::api::FuncGraphPtr &func_graph, const int32_t &data,
                                                   const std::string &node_name);

mindspore::ParameterPtr BuildIntVecParameterNode(const mindspore::api::FuncGraphPtr &func_graph,
                                                 const std::vector<int32_t> &data, const std::string &node_name);

mindspore::ParameterPtr BuildIntVec2DParameterNode(const mindspore::api::FuncGraphPtr &func_graph,
                                                   const std::vector<std::vector<int32_t>> &data,
                                                   const std::string &node_name);

mindspore::ParameterPtr BuildFloatValueParameterNode(const mindspore::api::FuncGraphPtr &func_graph, const float &data,
                                                     const std::string &node_name);

mindspore::CNodePtr GenTransposeNode(const mindspore::api::FuncGraphPtr &func_graph,
                                     const mindspore::AnfNodePtr &input_node, const std::vector<int> &perm,
                                     const std::string &cnode_name);

mindspore::tensor::TensorPtr GetTensorInfo(const mindspore::AnfNodePtr &node);

std::string GetNameByAttr(const mindspore::CNodePtr &cnode, const std::string &attr_name);

STATUS GetInputCNodeNum(const mindspore::CNodePtr &cnode, size_t *cnode_num);

std::vector<std::vector<int>> CastToVec2DInt(const mindspore::ValuePtr &value);

std::string GetDynamicLibraryPathProvided();

template <typename T>
STATUS NHWC2NCHW(T *src_data, T *dst_data, std::vector<int32_t> shape) {
  if (shape.size() != kInputSizeFour) {
    MS_LOG(ERROR) << "The dim should be 4.";
    return RET_ERROR;
  }
  size_t batch = shape.at(0);
  size_t plane = shape.at(1) * shape.at(2);
  size_t channel = shape.at(3);
  for (size_t b = 0; b < batch; b++) {
    for (size_t p = 0; p < plane; p++) {
      for (size_t c = 0; c < channel; c++) {
        size_t src_idx = b * plane * channel + p * channel + c;
        size_t dst_idx = b * channel * plane + c * plane + p;
        dst_data[dst_idx] = src_data[src_idx];
      }
    }
  }
  return RET_OK;
}

template <typename T>
STATUS NCHW2NHWC(T *src_data, T *dst_data, std::vector<int32_t> shape) {
  if (shape.size() != kInputSizeFour) {
    MS_LOG(ERROR) << "The dim should be 4.";
    return RET_ERROR;
  }
  size_t batch = shape.at(0);
  size_t channel = shape.at(1);
  size_t plane = shape.at(2) * shape.at(3);
  for (size_t b = 0; b < batch; b++) {
    for (size_t c = 0; c < channel; c++) {
      for (size_t p = 0; p < plane; p++) {
        size_t src_idx = b * channel * plane + c * plane + p;
        size_t dst_idx = b * plane * channel + p * channel + c;
        dst_data[dst_idx] = src_data[src_idx];
      }
    }
  }
  return RET_OK;
}

inline size_t IntToSize(int u) {
  if (u < 0) {
    MS_LOG(WARNING) << "The int value(" << u << ") is less than 0.";
    return SIZE_MAX;
  }
  return static_cast<size_t>(u);
}

bool GetBoolAttr(const mindspore::AnfNodePtr &node, const std::string &attr_name);

STATUS GetDataTypeAndShape(const mindspore::ParameterPtr &param_node, mindspore::TypeId *data_type,
                           ShapeVector *shape_vector);

STATUS GetShapeVectorFromStringTensor(const mindspore::tensor::TensorPtr &tensor_info, ShapeVector *shape_vector,
                                      size_t *offset);

STATUS GetParameterShape(const mindspore::ParameterPtr &param_node, std::vector<int64_t> *shape_vector);

std::string FormatEnumToString(mindspore::Format format);

std::vector<std::string> StringSplit(std::string str, const std::string &pattern);

STATUS FetchShapeFromAbstract(const mindspore::abstract::AbstractBasePtr &abstract, ShapeVector *shape);
}  // namespace nnie
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_NNIE_COMMON_UTILS_H
