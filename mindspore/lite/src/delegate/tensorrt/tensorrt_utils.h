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
#ifndef MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_UTILS_H_
#define MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_UTILS_H_
#include <vector>
#include <NvInfer.h>
#include "src/delegate/tensorrt/op/tensorrt_op.h"
#include "mindspore/core/ir/dtype/type_id.h"
#include "schema/ops_generated.h"

namespace mindspore::lite {
nvinfer1::DataType GetCudaTypeByMsType(mindspore::TypeId ms_type);

nvinfer1::Dims GetCudaDimsByMsShape(const std::vector<int> &shape);

nvinfer1::Dims GetCudaDimsByMsData(void *data, int size);

nvinfer1::DataType DataTypeConverter(TypeId type_id);

nvinfer1::IShuffleLayer *NHWC2NCHW(nvinfer1::INetworkDefinition *network, nvinfer1::ITensor &input);

nvinfer1::IShuffleLayer *NCHW2NHWC(nvinfer1::INetworkDefinition *network, nvinfer1::ITensor &input);

nvinfer1::ActivationType ActivationTypeConverter(schema::ActivationType ms_code);

nvinfer1::ITensor *CreateConstantTensorFromMS(nvinfer1::INetworkDefinition *network, tensor::MSTensor *ms_tensor);
nvinfer1::ITensor *ConvertTensorWithExpandDims(nvinfer1::INetworkDefinition *network, tensor::MSTensor *ms_tensor,int expand_shape_size);
nvinfer1::ITensor *CreateBroadcastTensorFromScalar(nvinfer1::INetworkDefinition *network, Vector<int> shape,
                                                  float value);
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_SRC_RUNTIME_DELEGATE_TENSORRT_UTILS_H_