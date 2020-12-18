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

#include "tools/converter/parser/tflite/tflite_custom_parser.h"
#include <map>
#include <memory>
#include <vector>
#include "flatbuffers/flexbuffers.h"

#include "c_ops/audio_spectrogram.h"
#include "c_ops/custom_extract_features.h"
#include "c_ops/custom_normalize.h"
#include "c_ops/custom_predict.h"
#include "c_ops/detection_post_process.h"
#include "c_ops/identity.h"
#include "c_ops/fft_real.h"
#include "c_ops/fft_imag.h"
#include "c_ops/mfcc.h"
#include "c_ops/rfft.h"

namespace mindspore {
namespace lite {
STATUS TfliteCustomParser::DetectPostProcess(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                             const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::DetectionPostProcessT> attr = std::make_unique<schema::DetectionPostProcessT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }

  auto attr_map = flexbuffers::GetRoot(custom_attr).AsMap();
  attr->format = schema::Format::Format_NHWC;
  attr->inputSize = tflite_op->inputs.size();
  attr->hScale = attr_map["h_scale"].AsFloat();
  attr->wScale = attr_map["w_scale"].AsFloat();
  attr->xScale = attr_map["x_scale"].AsFloat();
  attr->yScale = attr_map["y_scale"].AsFloat();
  attr->NmsIouThreshold = attr_map["nms_iou_threshold"].AsFloat();
  attr->NmsScoreThreshold = attr_map["nms_score_threshold"].AsFloat();
  attr->MaxDetections = attr_map["max_detections"].AsInt32();
  if (attr_map["detections_per_class"].IsNull()) {
    attr->DetectionsPerClass = 100;
  } else {
    attr->DetectionsPerClass = attr_map["detections_per_class"].AsInt32();
  }
  attr->MaxClassesPerDetection = attr_map["max_classes_per_detection"].AsInt32();
  attr->NumClasses = attr_map["num_classes"].AsInt32();
  if (attr_map["use_regular_nms"].IsNull()) {
    attr->UseRegularNms = false;
  } else {
    attr->UseRegularNms = attr_map["use_regular_nms"].AsBool();
  }
  if (attr_map["_output_quantized"].IsNull()) {
    attr->OutQuantized = false;
  } else {
    attr->OutQuantized = attr_map["_output_quantized"].AsBool();
  }

  op->primitive->value.type = schema::PrimitiveType_DetectionPostProcess;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::AudioSpectrogram(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                            const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::AudioSpectrogramT> attr = std::make_unique<schema::AudioSpectrogramT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  auto attr_map = flexbuffers::GetRoot(custom_attr).AsMap();
  attr->windowSize = attr_map["window_size"].AsInt64();
  attr->stride = attr_map["stride"].AsInt64();
  attr->magSquare = attr_map["magnitude_squared"].AsBool();

  op->primitive->value.type = schema::PrimitiveType_AudioSpectrogram;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::Mfcc(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::MfccT> attr = std::make_unique<schema::MfccT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  auto attr_map = flexbuffers::GetRoot(custom_attr).AsMap();
  attr->freqUpperLimit = attr_map["upper_frequency_limit"].AsInt64();
  attr->freqLowerLimit = attr_map["lower_frequency_limit"].AsInt64();
  attr->filterBankChannelNum = attr_map["filterbank_channel_count"].AsInt64();
  attr->dctCoeffNum = attr_map["dct_coefficient_count"].AsInt64();

  op->primitive->value.type = schema::PrimitiveType_Mfcc;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::Predict(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                   const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::CustomPredictT> attr = std::make_unique<schema::CustomPredictT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  attr->outputNum = reinterpret_cast<const int *>(custom_attr.data())[0];
  attr->weightThreshold = reinterpret_cast<const float *>(custom_attr.data())[1];
  op->primitive->value.type = schema::PrimitiveType_CustomPredict;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::Normalize(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                     const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::CustomNormalizeT> attr = std::make_unique<schema::CustomNormalizeT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  op->primitive->value.type = schema::PrimitiveType_CustomNormalize;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::ExtractFeatures(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                           const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::CustomExtractFeaturesT> attr = std::make_unique<schema::CustomExtractFeaturesT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  op->primitive->value.type = schema::PrimitiveType_CustomExtractFeatures;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::Rfft(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                const std::unique_ptr<tflite::ModelT> &tflite_model,
                                const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph) {
  std::unique_ptr<schema::RfftT> attr = std::make_unique<schema::RfftT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  std::vector<int> fft_length;
  if (GetTfliteData(tflite_op->inputs[1], tflite_subgraph->tensors, tflite_model->buffers, fft_length)) {
    MS_LOG(ERROR) << "rfft -> fftLength get failed";
    return RET_ERROR;
  }
  attr->fftLength = fft_length[0];
  op->primitive->value.type = schema::PrimitiveType_Rfft;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::FftReal(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                   const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::FftRealT> attr = std::make_unique<schema::FftRealT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  op->primitive->value.type = schema::PrimitiveType_FftReal;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::FftImag(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                   const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::FftImagT> attr = std::make_unique<schema::FftImagT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  op->primitive->value.type = schema::PrimitiveType_FftImag;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::Identity(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                    const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::IdentityT> attr = std::make_unique<schema::IdentityT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  op->primitive->value.type = schema::PrimitiveType_Identity;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

STATUS TfliteCustomParser::BatchMatMul(const std::vector<uint8_t> &custom_attr, schema::CNodeT *op,
                                       const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  std::unique_ptr<schema::MatMulT> attr = std::make_unique<schema::MatMulT>();
  if (attr == nullptr) {
    MS_LOG(ERROR) << "new op failed";
    return RET_NULL_PTR;
  }
  attr->transposeA = false;
  attr->transposeB = false;
  op->primitive->value.type = schema::PrimitiveType_MatMul;
  op->primitive->value.value = attr.release();
  return RET_OK;
}

PrimitiveC *TfliteCustomParser::ParseLitePrimitive(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                   const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto &tflite_subgraph = tflite_model->subgraphs.front();
  auto op = new schema::CNodeT;
  op->primitive = std::make_unique<schema::PrimitiveT>();
  if (op->primitive == nullptr) {
    MS_LOG(ERROR) << "op->primitive is null";
    return nullptr;
  }
  const auto &custom_attr = tflite_op->custom_options;
  const auto &opcode_index = tflite_op->opcode_index;
  const auto &custom_type = tflite_model->operator_codes[opcode_index]->custom_code;
  int status = RET_OK;
  if (custom_type == "TFLite_Detection_PostProcess") {
    status = DetectPostProcess(custom_attr, op, tflite_op);
  } else if (custom_type == "Predict") {
    status = Predict(custom_attr, op, tflite_op);
  } else if (custom_type == "Normalize") {
    status = Normalize(custom_attr, op, tflite_op);
  } else if (custom_type == "ExtractFeatures") {
    status = ExtractFeatures(custom_attr, op, tflite_op);
  } else if (custom_type == "AudioSpectrogram") {
    status = AudioSpectrogram(custom_attr, op, tflite_op);
  } else if (custom_type == "Mfcc") {
    status = Mfcc(custom_attr, op, tflite_op);
  } else if (custom_type == "FlexRFFT") {
    status = Rfft(custom_attr, op, tflite_op, tflite_model, tflite_subgraph);
  } else if (custom_type == "FlexReal") {
    status = FftReal(custom_attr, op, tflite_op);
  } else if (custom_type == "FlexImag") {
    status = FftImag(custom_attr, op, tflite_op);
  } else {
    MS_LOG(ERROR) << "the custom op hasn't been supported now";
    status = RET_NOT_FIND_OP;
  }
  if (status != RET_OK) {
    return nullptr;
  }
  auto primitive = op->primitive.release();
  delete op;
  return PrimitiveC::Create(primitive);
}

mindspore::PrimitiveC *TfliteCustomParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                 const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_ASSERT(tflite_op != nullptr);
  MS_ASSERT(tflite_model != nullptr);

  const auto &custom_attr = tflite_op->custom_options;
  const auto &opnode = tflite_model->operator_codes.at(tflite_op->opcode_index);
  if (opnode == nullptr) {
    MS_LOG(ERROR) << "opnode is null";
    return nullptr;
  }
  const auto &custom_type = opnode->custom_code;
  if (custom_type == "TFLite_Detection_PostProcess") {
    return DetectPostProcess(custom_attr, tflite_op);
  } else if (custom_type == "Predict") {
    return Predict(custom_attr);
  } else if (custom_type == "Normalize") {
    return Normalize();
  } else if (custom_type == "ExtractFeatures") {
    return ExtractFeatures();
  } else if (custom_type == "AudioSpectrogram") {
    return AudioSpectrogram(custom_attr);
  } else if (custom_type == "Mfcc") {
    return Mfcc(custom_attr);
  } else if (custom_type == "FlexRFFT") {
    return Rfft(custom_attr, tflite_op, tflite_model);
  } else if (custom_type == "FlexReal") {
    return FftReal();
  } else if (custom_type == "FlexImag") {
    return FftImag();
  } else {
    MS_LOG(ERROR) << "the custom op hasn't been supported now";
    return nullptr;
  }
}

mindspore::PrimitiveC *TfliteCustomParser::DetectPostProcess(const std::vector<uint8_t> &custom_attr,
                                                             const std::unique_ptr<tflite::OperatorT> &tflite_op) {
  auto primitive_c = new (std::nothrow) mindspore::DetectionPostProcess();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new DetectionPostProcess failed";
    return nullptr;
  }

  auto attr_map = flexbuffers::GetRoot(custom_attr).AsMap();
  primitive_c->set_format(mindspore::Format_NHWC);
  primitive_c->set_input_size(tflite_op->inputs.size());
  primitive_c
    ->set_scale({attr_map["h_scale"].AsFloat(), attr_map["w_scale"].AsFloat(), attr_map["x_scale"].AsFloat(),
                 attr_map["y_scale"].AsFloat()})
      primitive_c->set_nms_iou_threshold(attr_map["nms_iou_threshold"].AsFloat());
  primitive_c->set_nms_score_threshold(attr_map["nms_score_threshold"].AsFloat());
  primitive_c->set_max_detections(attr_map["max_detections"].AsInt64());
  if (attr_map["detections_per_class"].IsNull()) {
    primitive_c->set_detections_per_class(100);
  } else {
    primitive_c->set_detections_per_class(attr_map["detections_per_class"].AsInt64());
  }
  primitive_c->set_max_classes_per_detection(attr_map["max_classes_per_detection"].AsInt64());
  primitive_c->set_num_classes(attr_map["num_classes"].AsInt64());
  if (attr_map["use_regular_nms"].IsNull()) {
    primitive_c->set_use_regular_nms(false);
  } else {
    primitive_c->set_use_regular_nms(attr_map["use_regular_nms"].AsBool());
  }

  if (attr_map["_output_quantized"].IsNull()) {
    primitive_c->set_out_quantized(false);
  } else {
    primitive_c->set_out_quantized(attr_map["_output_quantized"].AsBool());
  }
  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::AudioSpectrogram(const std::vector<uint8_t> &custom_attr) {
  auto primitive_c = new (std::nothrow) mindspore::AudioSpectrogram();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new AudioSpectrogram failed";
    return nullptr;
  }

  auto attr_map = flexbuffers::GetRoot(custom_attr).AsMap();
  primitive_c->set_window_size(attr_map["window_size"].AsInt64());
  primitive_c->set_stride(attr_map["stride"].AsInt64());
  primitive_c->set_mag_square(attr_map["magnitude_squared"].AsBool());

  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::Mfcc(const std::vector<uint8_t> &custom_attr) {
  auto primitive_c = new (std::nothrow) mindspore::Mfcc();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Mfcc failed";
    return nullptr;
  }

  auto attr_map = flexbuffers::GetRoot(custom_attr).AsMap();
  primitive_c->set_freq_upper_limit(attr_map["upper_frequency_limit"].AsInt64());
  primitive_c->set_freq_lower_limit(attr_map["lower_frequency_limit"].AsInt64());
  primitive_c->set_filter_bank_channel_num(attr_map["filterbank_channel_count"].AsInt64());
  primitive_c->set_dct_coeff_num(attr_map["dct_coefficient_count"].AsInt64());

  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::Predict(const std::vector<uint8_t> &custom_attr) {
  auto primitive_c = new (std::nothrow) mindspore::CustomPredict();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new CustomPredict failed";
    return nullptr;
  }

  primitive_c->set_outputNum(reinterpret_cast<const int64_t *>(custom_attr.data())[0]);
  primitive_c->set_weight_threshold(reinterpret_cast<const float *>(custom_attr.data())[1]);

  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::Normalize() {
  auto primitive_c = new (std::nothrow) mindspore::CustomNormalize();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new CustomNormalize failed";
    return nullptr;
  }
  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::ExtractFeatures() {
  auto primitive_c = new (std::nothrow) mindspore::CustomExtractFeatures();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new ConvCustomExtractFeatures2D failed";
    return nullptr;
  }
  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::Rfft(const std::vector<uint8_t> &custom_attr,
                                                const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                                const std::unique_ptr<tflite::ModelT> &tflite_model) {
  MS_ASSERT(tflite_op != nullptr);
  MS_ASSERT(tflite_model != nullptr);

  auto primitive_c = new (std::nothrow) mindspore::Rfft();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Rfft failed";
    return nullptr;
  }

  auto &tflite_subgraph = tflite_model->subgraphs.front();
  if (tflite_subgraph == nullptr) {
    MS_LOG(ERROR) << "tflite_subgraph failed";
    return nullptr;
  }
  std::vector<int64_t> fft_length;
  if (GetTfliteData(tflite_op->inputs[1], tflite_subgraph->tensors, tflite_model->buffers, fft_length)) {
    MS_LOG(ERROR) << "rfft -> fftLength get failed";
    return nullptr;
  }
  primitive_c->set_fft_length(fft_length[0]);

  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::FftReal() {
  auto primitive_c = new (std::nothrow) mindspore::FftReal();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new FftReal failed";
    return nullptr;
  }
  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::FftImag() {
  auto primitive_c = new (std::nothrow) mindspore::FftImag();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new FftImag failed";
    return nullptr;
  }
  return primitive_c;
}

mindspore::PrimitiveC *TfliteCustomParser::Identity() {
  auto primitive_c = new (std::nothrow) mindspore::Identity();
  if (primitive_c == nullptr) {
    MS_LOG(ERROR) << "new Identity failed";
    return nullptr;
  }
  return primitive_c;
}

TfliteNodeRegister g_tfliteCustomParser(tflite::BuiltinOperator_CUSTOM, new TfliteCustomParser());
}  // namespace lite
}  // namespace mindspore
