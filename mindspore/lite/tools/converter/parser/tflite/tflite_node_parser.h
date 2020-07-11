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

#ifndef PREDICT_TFLITE_NODE_PARSER_H
#define PREDICT_TFLITE_NODE_PARSER_H

#include "utils/log_adapter.h"
#include "mindspore/lite/schema/inner/model_generated.h"
#include "mindspore/lite/tools/converter/parser/tflite/tflite_util.h"
#include "mindspore/lite/tools/converter/schema/inner/schema_generated.h"
#include "mindspore/lite/tools/converter/common/tensor_util.h"
#include "mindspore/ccsrc/ir/dtype/type_id.h"
namespace mindspore {
namespace lite {
class TfliteNodeParser {
 public:
  TfliteNodeParser(const std::string &nodeName) : name(nodeName){};

  virtual ~TfliteNodeParser(){};

  virtual STATUS Parse(const std::unique_ptr<tflite::OperatorT> &tfliteOp,
                       const std::vector<std::unique_ptr<tflite::TensorT>> &tfliteTensors,
                       const std::vector<std::unique_ptr<tflite::BufferT>> &tfliteModelBuffer,
                       const std::vector<std::unique_ptr<tflite::OperatorCodeT>> &tfliteOpSet, schema::CNodeT *op,
                       TensorCache *tensor_cache, bool quantizedModel) = 0;

  STATUS ParseWeight(const std::vector<tflite::TensorT *> &weight_tenosr,
                     const std::vector<std::unique_ptr<tflite::BufferT>> &tfliteModelBuffer, TensorCache *tensor_cache,
                     schema::Format format);

  STATUS ParseBias(const std::vector<tflite::TensorT *> &weight_tenosr,
                   const std::vector<std::unique_ptr<tflite::BufferT>> &tfliteModelBuffer, TensorCache *tensor_cache);

  STATUS CopyTfliteTensorData(const std::vector<std::unique_ptr<tflite::BufferT>> &tfliteModelBuffer,
                              const tflite::TensorT *tflite_tensor, schema::TensorT *tensor);

  TypeId GetTfliteDataType(const tflite::TensorType &tflite_data_type);

 protected:
  bool isQuantizedModel();

 protected:
  const std::string &name;
  bool quantizedModel;
};
}  // namespace lite
}  // namespace mindspore

#endif  // PREDICT_TFLITE_NODE_PARSER_H
