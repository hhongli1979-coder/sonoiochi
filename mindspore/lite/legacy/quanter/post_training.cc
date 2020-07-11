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
#include <fstream>
#include <dirent.h>
#include <sys/stat.h>
#include "post_training.h"
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "google/protobuf/text_format.h"
#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/imgproc/imgproc.hpp"
#include "quantize_util.h"
#include "common/common.h"
#include "common/mslog.h"
#include "securec/include/securec.h"
#include "converter/common/tensor_util.h"
#include "common/file_utils.h"
#include "converter/common/node_util.h"

using std::string;
using std::vector;

namespace mindspore {
namespace predict {
inline namespace quant {

struct DivergInfo {
  std::vector<float> mHistogram;
  OpDefT *mOp;
  int mBinNum;
  float mInterval = 0;
  float mMax;
  float mMin;
  int mBestT = 0;
  size_t bitNum;
  DivergInfo(OpDefT *op, int numBin, size_t bitNum) {
    this->mOp = op;
    this->mBinNum = numBin;
    this->bitNum = bitNum;
    mHistogram.resize(mBinNum);
    mMax = FLT_MIN;
    mMin = FLT_MAX;
    std::fill(mHistogram.begin(), mHistogram.end(), 1.0e-7);
  }

STATUS RecordMaxValue(std::vector<float> datas) {
    for (float data : datas) {
        mMax = std::max(data, mMax);
        mMin = std::min(data, mMin);
    }
    return RET_OK;
}

void UpdateInterval() {this->mInterval = (this->mMax - this->mMin) / static_cast<float>(mBinNum);}

STATUS UpdateHistogram(std::vector<float> data, std::vector<int64_t> shape) {
    int64_t channel = shape[NCHW_C];
    int64_t size;
    //for input shape op : squeeze
    if (shape.size() < 3) {
        size = 1;
    } else {
        size = shape[NCHW_W] * shape[NCHW_H];
    }
    for (int64_t i = 0; i < channel; i++) {
      for (int64_t j = 0; j < size; j++) {
        int64_t index = j + i * size;
        if (data[index] != 0) {
          const int binIndex = std::min(static_cast<int>(std::fabs(data[index] - this->mMin) / this->mInterval),
                                        mBinNum - 1);
          this->mHistogram[binIndex]++;
        }
      }
    }
    return RET_OK;
  }

  void DumpHistogram() {
    MS_LOGI("Print node %s Histogram", this->mOp->name.c_str());
    for (float item : this->mHistogram) {
      std::cout << item << " ";
    }
    std::cout << std::endl;
  }

  STATUS ComputeThreshold() {
    // normalize histogram
    float sum = 0.0f;
    std::for_each(this->mHistogram.begin(), this->mHistogram.end(), [&sum](float item) { sum += item; });
    std::for_each(this->mHistogram.begin(), this->mHistogram.end(), [sum](float &item) { item /= sum; });
    // compute the T
    constexpr int targetBinNums = 128;
    int threshold = targetBinNums;
    float minKLDivergence = 10000.0f;
    float afterThresholdSum = 0.0f;
    std::for_each(this->mHistogram.begin() + targetBinNums, this->mHistogram.end(),
                  [&afterThresholdSum](float item) { afterThresholdSum += item; });
    for (int i = targetBinNums; i < this->mBinNum; ++i) {
      std::vector<float> quantizedHistogram(targetBinNums);
      std::vector<float> candidateHistogram(i);
      std::vector<float> expandedHistogram(i);
      std::copy(this->mHistogram.begin(), this->mHistogram.begin() + i, candidateHistogram.begin());
      candidateHistogram[i - 1] += afterThresholdSum;
      afterThresholdSum -= this->mHistogram[i];

      const float binInterval = (float)i / (float)targetBinNums;

      // merge i bins to target bins
      for (int j = 0; j < targetBinNums; ++j) {
        const float start = j * binInterval;
        const float end = start + binInterval;
        const int leftUpper = static_cast<int>(std::ceil(start));
        if (leftUpper > start) {
            const double leftScale = leftUpper - start;
            quantizedHistogram[j] += leftScale * this->mHistogram[leftUpper - 1];
        }
        const int rightLower = static_cast<int>(std::floor(end));
        if (rightLower < end) {
            const double rightScale = end - rightLower;
            quantizedHistogram[j] += rightScale * this->mHistogram[rightLower];
        }
        std::for_each(this->mHistogram.begin() + leftUpper, this->mHistogram.begin() + rightLower,
                      [&quantizedHistogram, j](float item) { quantizedHistogram[j] += item; });
    }
    // expand target bins to i bins
    for (int j = 0; j < targetBinNums; ++j) {
        const float start = j * binInterval;
        const float end = start + binInterval;
        float count = 0;
        const int leftUpper = static_cast<int>(std::ceil(start));
        double leftScale = 0.0f;
        if (leftUpper > start) {
          leftScale = leftUpper - start;
          if (this->mHistogram[leftUpper - 1] != 0) {
            count += leftScale;
          }
        }
        const int rightLower = static_cast<int>(std::floor(end));
        double rightScale = 0.0f;
        if (rightLower < end) {
          rightScale = end - rightLower;
          if (this->mHistogram[rightLower] != 0) {
            count += rightScale;
          }
        }
        std::for_each(this->mHistogram.begin() + leftUpper, this->mHistogram.begin() + rightLower, [&](float n) {
          if (n != 0) {
            count += 1;
          }
        });
        if (count == 0) {
          continue;
        }
        const float toExpandValue = quantizedHistogram[j] / count;
        if (leftUpper > start && this->mHistogram[leftUpper - 1] != 0) {
          expandedHistogram[leftUpper - 1] += toExpandValue * leftScale;
        }
        if (rightLower < end && this->mHistogram[rightLower] != 0) {
          expandedHistogram[rightLower] += toExpandValue * rightScale;
        }
        for (int k = leftUpper; k < rightLower; ++k) {
          if (this->mHistogram[k] != 0) {
            expandedHistogram[k] += toExpandValue;
          }
        }
    }
    auto KLDivergence = [candidateHistogram, expandedHistogram]() {
        float result = 0.0f;
        const int size = candidateHistogram.size();
        for (int i = 0; i < size; ++i) {
          if (candidateHistogram[i] != 0) {
            if (expandedHistogram[i] == 0) {
              result += 1.0f;
            } else {
              result += (candidateHistogram[i] * std::log(candidateHistogram[i] / expandedHistogram[i]));
            }
          }
        }
        return result;
      };
      const float curKL = KLDivergence();
      if (curKL < minKLDivergence) {
        minKLDivergence = curKL;
        threshold = i;
      }
    }
    this->mBestT = threshold;
  }

  std::pair<OpDefT *, float> GetScale() {
    float max = ((static_cast<float>(this->mBestT) + 0.5f) * this->mInterval) + this->mMin;
    float min = this->mMin;
    MS_ASSERT((1 << (unsigned int)bitNum) - 1 != 0);
    double scale = (max - min) / ((1 << (unsigned int)bitNum) - 1);
    MS_ASSERT(scale != 0);
    int32_t offset = 0 - round(min / scale);
    return std::make_pair(this->mOp, scale);
  }

  std::pair<OpDefT *, int32_t> GetZeropoint() {
    float max = ((static_cast<float>(this->mBestT) + 0.5f) * this->mInterval) + this->mMin;
    float min = this->mMin;
    MS_ASSERT((1 << (unsigned int)bitNum) - 1 != 0);
    double scale = (max - min) / ((1 << (unsigned int)bitNum) - 1);
    int quantMin = 0;
    int quantMax = (1 << (unsigned int)bitNum) - 1;
    auto quantMinFloat = static_cast<double>(quantMin);
    auto quantMaxFloat = static_cast<double>(quantMax);
    MS_ASSERT(scale != 0);
    const double zeroPointFromMin = quantMinFloat - min / scale;
    const double zeroPointFromMax = quantMaxFloat - max / scale;
    const double zpFromMinError = std::abs(quantMinFloat) + std::abs(min / scale);
    const double zpFromMaxError = std::abs(quantMaxFloat) + std::abs(max / scale);
    const double zpDouble = zpFromMinError < zpFromMaxError ? zeroPointFromMin : zeroPointFromMax;
    int zeroPoint;
    if (zpDouble < quantMinFloat) {
        zeroPoint = quantMin;
    } else if (zpDouble > quantMaxFloat) {
        zeroPoint = quantMax;
    } else {
        zeroPoint = static_cast<int32_t>(std::round(zpDouble));
    }
    return std::make_pair(this->mOp, zeroPoint);
  }
};
std::unordered_map<OpDefT *, float> Calibrator::GetResult(std::unordered_map<std::string,
                                                          std::unique_ptr<DivergInfo>>* mDivergInfo) {
  std::unordered_map<OpDefT *, float> result;
  for (auto iter = mDivergInfo->begin(); iter != mDivergInfo->end(); iter++) {
    DivergInfo *info = iter->second.get();
    info->bitNum = 8;
    auto item = info->GetScale();
    result.insert(item);
  }
  return result;
}
std::unordered_map<OpDefT *, int32_t > Calibrator::GetZeropoint(std::unordered_map<std::string,
                                                                std::unique_ptr<DivergInfo>> *mDivergInfo) {
  std::unordered_map<OpDefT *, int32_t > result;
  for (auto iter = mDivergInfo->begin(); iter != mDivergInfo->end(); iter++) {
      DivergInfo *info = iter->second.get();
      info->bitNum = 8;
      auto zeropoint  = info->GetZeropoint();
      result.insert(zeropoint);
  }
  return result;
}

std::map<OpDefT *, mindspore::predict::quant::MaxMin> Calibrator::GetMinMax(std::unordered_map<std::string,
                                                                            std::unique_ptr<DivergInfo>> *mDivergInfo) {
    std::map<OpDefT *, mindspore::predict::quant::MaxMin > result;
    for (auto iter = mDivergInfo->begin(); iter != mDivergInfo->end(); iter++) {
        DivergInfo *info = iter->second.get();
        mindspore::predict::quant::MaxMin input_maxmin;
        input_maxmin.min = info->mMin;
        input_maxmin.max = info->mMax;
        result[info->mOp] = input_maxmin;
    }
    return result;
}

void Calibrator::Dump() {
  for (auto iter = this->input_mDivergInfo.begin(); iter != this->input_mDivergInfo.end(); iter++) {
    DivergInfo *info = iter->second.get();
    info->DumpHistogram();
  }
}
std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* Calibrator::GetInputmDivergInfo(){
  return &this->input_mDivergInfo;
}

std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* Calibrator::GetOutputmDivergInfo(){
  return &this->output_mDivergInfo;
}

STATUS Calibrator::RecordMaxValue(std::string opName, vector<float> data,
                                  std::unordered_map<std::string, std::unique_ptr<DivergInfo>> *mDivergInfo) {
  auto got = (*mDivergInfo).find(opName);
  if (got != (*mDivergInfo).end()) {
     ((*got).second)->RecordMaxValue(data);
  }
  return RET_OK;
}

STATUS Calibrator::ComputeThreshold() {
  for (auto iter = this->input_mDivergInfo.begin(); iter != this->input_mDivergInfo.end(); iter++) {
    DivergInfo *info = iter->second.get();
    info->ComputeThreshold();
  }
  for (auto iter = this->output_mDivergInfo.begin(); iter != this->output_mDivergInfo.end(); iter++) {
    DivergInfo *info = iter->second.get();
    info->ComputeThreshold();
  }
  return RET_OK;
}

STATUS Calibrator::UpdateDivergInverval(std::unordered_map<std::string, std::unique_ptr<DivergInfo>> *mDivergInfo) {
  for (auto iter = (*mDivergInfo).begin(); iter != (*mDivergInfo).end(); iter++) {
    DivergInfo *info = iter->second.get();
    info->UpdateInterval();
  }
  return RET_OK;
}

STATUS Calibrator::UpdateDataFrequency(std::string opName, vector<float> data, vector<int64_t> shape,
                                       std::unordered_map<std::string,std::unique_ptr<DivergInfo>>* mDivergInfo) {
  auto got = (*mDivergInfo).find(opName);
  if (got != (*mDivergInfo).end()) {
    ((*got).second)->UpdateHistogram(data, shape);
  }
  return RET_OK;
}

STATUS Calibrator::AddQuantizedOp(OpDefT *node) {
  if (node == nullptr) {
    MS_LOGE("to be quantized node is null");
    return RET_ERROR;
  }
  string node_name = string(node->name);
  std::unique_ptr<DivergInfo> input_diverg = std::unique_ptr<DivergInfo>(new DivergInfo(node, 2048, bitNum));
  std::unique_ptr<DivergInfo> output_diverg = std::unique_ptr<DivergInfo>(new DivergInfo(node, 2048, bitNum));

  input_mDivergInfo.insert(std::make_pair<string, std::unique_ptr<DivergInfo>>(string(node->name),
                           std::move(input_diverg)));
  output_mDivergInfo.insert(std::make_pair<string, std::unique_ptr<DivergInfo>>(string(node->name),
                            std::move(output_diverg)));
  return RET_OK;
}

void Calibrator::AddImage(const string file) {
  auto exist = [](const string file) {
    struct stat buf;
    return stat(file.c_str(), &buf) == 0;
  };
  if (exist(file)) {
    MS_LOGI("load image %s.", file.c_str());
    this->mImages.push_back(file);
  } else {
    MS_LOGW("Invaild image file path %s", file.c_str());
  }
}

STATUS Calibrator::GenerateInputData(const int index, Tensor *tensor) const {
  string path = mImages[index];
  MS_LOGI("read image %s", path.c_str());
  char *input_list = (char *)path.data();
  size_t size;
  char *binBuf = ReadFile(input_list, &size);
  auto *rawinputDatas = reinterpret_cast<const float *>(binBuf);
  auto mobilenet_input = const_cast<float *>(rawinputDatas);
  tensor->SetData(mobilenet_input);
  return RET_OK;
}

STATUS Calibrator::CollectImages() {
  // check image file path
  DIR *root = opendir(mParam->image_path().c_str());
  if (root == nullptr) {
    MS_LOGE("invalid image path");
    return RET_PARAM_INVALID;
  }
  struct dirent *imageDir = readdir(root);
  int count = 0;
  while (imageDir != nullptr) {
    if (imageDir->d_name[0] != '.') {
      const std::string fileName = mParam->image_path() + "/" + imageDir->d_name;
      if (mParam->batch_count() == 0) {
        this->AddImage(fileName);
        count++;
      } else if (count < mParam->batch_count()) {
        this->AddImage(fileName);
        count++;
      } else {
        break;
      }
    }
    imageDir = readdir(root);
  }
  closedir(root);
  return RET_OK;
}

STATUS Calibrator::ReadProtoTxt() {
  if (mConfigPath.empty() || mConfigPath.length() > PATH_MAX) {
    MS_LOGE("invalid config path!");
    return RET_PARAM_INVALID;
  }
  // check whether config file path is valid
  char *resolvedPath = new (std::nothrow) char[PATH_MAX]{0};
  if (resolvedPath == nullptr) {
    MS_LOGE("New an object failed.");
    return RET_ERROR;
  }
  if (nullptr != realpath(mConfigPath.c_str(), resolvedPath)) {
    mConfigPath = string(resolvedPath);
  }
  std::ifstream fs(mConfigPath.c_str(), std::ifstream::in);
  if (!fs.is_open()) {
    MS_LOGE("config proto file %s open failed.", mConfigPath.c_str());
    return RET_PARAM_INVALID;
  }
  google::protobuf::io::IstreamInputStream input(&fs);
  bool ret = google::protobuf::TextFormat::Parse(&input, mParam.get());
  if (ret == false) {
    MS_LOGE("call [google::protobuf::TextFormat::Parse] func ret fail, please check your text file.");
    return RET_PARAM_INVALID;
  }
  delete [] resolvedPath;
  fs.close();
  return RET_OK;
}

Calibrator::Calibrator(string path, size_t bitNum) : mConfigPath(path) {
  this->mParam = std::unique_ptr<ConfigParam>(new ConfigParam);
  this->bitNum = bitNum;
  if (this->mParam == nullptr) {
    MS_LOGE("creat config param failed!");
    return;
  }
}

PostTrainingQuantizer::PostTrainingQuantizer(GraphDefT *graph, string path, string bitNum) : Quantizer(graph) {
  this->bitNum = static_cast<size_t>(std::stoi(bitNum));
  mCalibrator = std::unique_ptr<Calibrator>(new Calibrator(path, this->bitNum));
  if (mCalibrator == nullptr) {
    MS_LOGE("creat calibrator failed!");
    return;
  }
}

STATUS PostTrainingQuantizer::DoQuant(double scale, int zeropoint, struct MaxMin* maxMin, TensorDefT *data) {
  if (!data->quantParams.empty()) {
    return RET_OK;
  }
  std::unique_ptr<QuantParamT> quantParam = std::unique_ptr<QuantParamT>(new QuantParamT);
  quantParam->scale = scale;
  quantParam->zeroPoint = zeropoint;
  quantParam->min = maxMin->min;
  quantParam->max = maxMin->max;
  quantParam->inited = true;
  quantParam->narrowRange = false;
  quantParam->numBits = bitNum;
  data->dataType = DataType_DT_FLOAT;
  data->quantParams.emplace_back(std::move(quantParam));
  return RET_OK;
}

STATUS PostTrainingQuantizer::DoWeightQuant(OpDefT *node, TensorDefT *filter) {
  const vector<int> dims = filter->dims;
  //perlayer
  auto status = QuantFilter(1, filter, QuantType_PostTraining, bitNum);
  if (status != RET_OK) {
    MS_LOGE("QuantFilter failed: %d", status);
    return status;
  }
  return RET_OK;
}

STATUS PostTrainingQuantizer::DoBiasQuant(TensorDefT *input, TensorDefT *weight, TensorDefT *bias) {
  if (input == nullptr || weight == nullptr || bias == nullptr) {
    MS_LOGE("null pointer dereferencing.");
    return RET_NULL_PTR;
  }

  vector<double> inputScales;
  vector<double> filterScales;
  vector<double> biasScales;
  size_t sizeX = input->quantParams.size();
  for (size_t i = 0; i < sizeX; i++) {
    auto scale = input->quantParams[i]->scale;
    inputScales.emplace_back(scale);
  }
  size_t sizeY = weight->quantParams.size();
  if (sizeX != sizeY) {
    if (sizeX > 1 && sizeY > 1) {
      MS_LOGE("input and filter's scale count cannot match!");
      return RET_ERROR;
    }
  }
  for (size_t i = 0; i < sizeY; i++) {
    auto scale = weight->quantParams[i]->scale;
    filterScales.push_back(scale);
  }
  size_t size = std::max(sizeX, sizeY);
  for (size_t i = 0; i < size; i++) {
    auto scaleX = sizeX > 1 ? inputScales[i] : inputScales[0];
    auto scaleY = sizeY > 1 ? filterScales[i] : filterScales[0];
    biasScales.push_back(scaleX * scaleY);
  }
  MS_ASSERT(!biasScales.empty());
  size_t bShapeSize = GetShapeSize(*bias);
  // set bias quant param
  bias->quantParams.clear();
  for (size_t i = 0; i < biasScales.size(); i++) {
    std::unique_ptr<QuantParamT> param(new (std::nothrow) QuantParamT());
    param->scale = biasScales[i];
    param->zeroPoint = 0;
    bias->quantParams.emplace_back(std::move(param));
  }
  // quant bias data
  int32_t *qDatas = new (std::nothrow) int32_t[bShapeSize];
  if (qDatas == nullptr) {
    MS_LOGE("null pointer dereferencing.");
    return RET_NULL_PTR;
  }
  float *rawDatas = (float *)(bias->data.data());
  double biasScaleTmp;
  for (size_t i = 0; i < bShapeSize; i++) {
    if (biasScales.size() == 1) {
        biasScaleTmp = biasScales[0];
    } else {
        biasScaleTmp = biasScales[i];
    }
    auto qData = (int32_t)std::round(rawDatas[i] / biasScaleTmp);
    qDatas[i] = qData;
  }
  auto ret = memcpy_s(bias->data.data(), bShapeSize * sizeof(int32_t), qDatas, bShapeSize * sizeof(int32_t));
  if (ret != EOK) {
    MS_LOGE("memcpy_s failed.");
    return RET_ERROR;
  }
  delete[] qDatas;
  bias->dataType = DataType_DT_INT32;
  return RET_OK;
}

STATUS PostTrainingQuantizer::reformatConvWeight(GraphDefT *graph) {
   for (auto &subGraph : graphDefT->subgraphs) {
      for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
          OpDefT *node = (*iter).get();
          bool isConv = false;
          kTransFilterType tansType;
          if ((*node).attr.type == OpT_Conv2D) {
              tansType = kKCHW2HWCK;
              isConv = true;
          }
          else if ((*node).attr.type == OpT_DepthwiseConv2D) {
              tansType = kCKHW2HWCK;
              isConv = true;
          }
          if (isConv) {
              auto status =  TransFilterFormat<uint8_t>(&(*subGraph.get()->allTensors.at(node->inputIndex[1])),
                                                        tansType);
              if (status != RET_OK) {
                  return status;
              }
              TensorDefT *weight = subGraph->allTensors.at(node->inputIndex[1]).get();
              weight->format = Format_HWCK;
              PostBitPack(weight, bitNum);
          }
      }
  }
}

STATUS PostTrainingQuantizer::QuantNode() {
  auto inputMinMax = this->mCalibrator->GetMinMax(this->mCalibrator->GetInputmDivergInfo());
  auto inputQNodes = this->mCalibrator->GetResult(this->mCalibrator->GetInputmDivergInfo());
  auto inputZeropoint = this->mCalibrator->GetZeropoint(this->mCalibrator->GetInputmDivergInfo());

  auto outputMinMax = this->mCalibrator->GetMinMax(this->mCalibrator->GetOutputmDivergInfo());
  auto outputQNodes = this->mCalibrator->GetResult(this->mCalibrator->GetOutputmDivergInfo());
  auto outputZeropoint = this->mCalibrator->GetZeropoint(this->mCalibrator->GetOutputmDivergInfo());

  for (auto &subGraph : graphDefT->subgraphs) {
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      OpDefT *node = (*iter).get();
      if (inputQNodes.find(node) == inputQNodes.end()) {
        node->quantType = QuantType_QUANT_NONE;
        continue;
      }
      auto inputIndexVec = node->inputIndex;
      if (inputIndexVec.size() <= 2 && node->attr.type != OpT_Conv2D && node->attr.type != OpT_DepthwiseConv2D) {
        int32_t qnodeOutputZeropoint = outputZeropoint[node];
         for (int i = 0; i < inputIndexVec.size(); i++) {
             TensorDefT *input = subGraph->allTensors.at(inputIndexVec[i]).get();
             if (input->refCount != MSCONST_WEIGHT_REFCOUNT) {
                 TensorDefT *input = subGraph->allTensors.at(inputIndexVec[i]).get();
                 int32_t qnodeInputZeropoint = inputZeropoint[node];
                 double inputScale = inputQNodes[node];
                 DoQuant(inputScale, qnodeInputZeropoint, &inputMinMax[node], input);
             } else {
                 input->dataType = DataType_DT_INT32;
			 }
         }
      } else {
      // do input quant
      TensorDefT *input = subGraph->allTensors.at(inputIndexVec[0]).get();
      double scale = inputQNodes[node];
      int32_t convInputzeropoint = inputZeropoint[node];
      DoQuant(scale, convInputzeropoint, &inputMinMax[node], input);
      // do weight quant
      TensorDefT *weight = subGraph->allTensors.at(inputIndexVec[1]).get();
      DoWeightQuant(node, weight);
      // do bias quant
      if (inputIndexVec.size() == 3) {
          TensorDefT *bias = subGraph->allTensors.at(inputIndexVec[2]).get();
          DoBiasQuant(input, weight, bias);
        }
      }
      //do output quant
      auto outputIndexVec = node->outputIndex;
      TensorDefT *output = subGraph->allTensors.at(outputIndexVec[0]).get();
      double OutputScale = outputQNodes[node];
      int32_t OutputZeropoint = outputZeropoint[node];
      DoQuant(OutputScale, OutputZeropoint, &outputMinMax[node], output);
      node->quantType = QuantType_PostTraining;
    }
  }
  auto status = reformatConvWeight(graphDefT);
  return RET_OK;
}

STATUS PostTrainingQuantizer::UpdateDivergInverval() {
  this->mCalibrator->UpdateDivergInverval(this->mCalibrator->GetInputmDivergInfo());
  this->mCalibrator->UpdateDivergInverval(this->mCalibrator->GetOutputmDivergInfo());
  return RET_OK;
}

/**
 * Pre Process
 * 1. generate config param
 *   1.1 read config file
 *   1.2 parse txt
 * 2. collect image files
 *   2.1 parse image files to input tensor
 * 3. save quantied node
 **/
STATUS PostTrainingQuantizer::PreProcess() {
  if (this->mCalibrator == nullptr) {
    MS_LOGE("calibrator is null!");
    return RET_ERROR;
  }
  // 1. generate config param
  STATUS status = mCalibrator->ReadProtoTxt();
  if (status != RET_OK) {
    MS_LOGE("read proto text failed!");
    return status;
  }
  // 2. collect image files
  status = mCalibrator->CollectImages();
  if (status != RET_OK) {
    MS_LOGE("collect images failed!");
    return status;
  }
  // 3. collect to be quantized operators
  // TODO from user input
  QuantStrategy strategy(10);
  for (auto &subGraph : graphDefT->subgraphs) {
    for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
      OpDefT *node = (*iter).get();
      if (strategy.CanOpPostQuantized(*(subGraph.get()), *node) == true) {
        MS_LOGI("node %s will be quantized", node->name.c_str());
        mCalibrator->AddQuantizedOp(node);
      }
    }
  }
  return RET_OK;
}

STATUS PostTrainingQuantizer::CheckTensorVec(std::string nodeName, std::vector<Tensor *>* tensorVec) const {
    if (tensorVec->size() < 1) {
        MS_LOGE("node %s's input tensors is 0", nodeName.c_str());
        return RET_ERROR;
    }
    Tensor *tensor = (*tensorVec)[0];
    if (tensor->GetDataType() != DataType_DT_FLOAT && tensor->RefCount() != MSCONST_WEIGHT_REFCOUNT) {
        MS_LOGD("node %s will not quantize", nodeName.c_str());
    }
    return RET_OK;
}

/**
 * 1. create input tensor
 * 2. insert callback to session
 * 3. run session
 **/
STATUS PostTrainingQuantizer::DoInference() {
  STATUS status = RET_OK;
  for (size_t i = 0; i < mCalibrator->GetBatchNum(); i++) {
    // TODO when model has inputs count > 1
    // get input tensor
    vector<Tensor *> inputs = mSession->GetInput();
    if (inputs.size() > 1) {
      MS_LOGE("model's input tensor size %zu > 1.", inputs.size());
      return RET_ERROR;
    }
    status = mCalibrator->GenerateInputData(i, inputs.front());
    if (status != RET_OK) {
      MS_LOGE("generate input data from images failed!");
      return RET_ERROR;
    }
    /**
     * struct CallBackParam {
         std::string nodeType;
         NODE_ID nodeName;
         std::unordered_set<NODE_ID> depends;
         int opExecResult;
       };
    */
    TensorCallBack beforeCallBack = [&](std::vector<Tensor *> *beforeInputs, std::vector<Tensor *> *beforeOutputs,
                                        const CallBackParam &callParam) {
      if (PostTrainingQuantizer::CheckTensorVec(callParam.nodeName.c_str(), beforeInputs) != RET_OK) {
          return false;
      }
      Tensor *tensor = (*beforeInputs)[0];
      const float *tData = static_cast<const float *>(tensor->GetData());
      size_t shapeSize = tensor->GetElementSize();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->RecordMaxValue(callParam.nodeName, data, this->mCalibrator->GetInputmDivergInfo());
      return true;
    };
    // func
    TensorCallBack afterCallBack = [&](std::vector<Tensor *> *afterInputs, std::vector<Tensor *> *afterOutputs,
                                       const CallBackParam &callParam) {
      if (PostTrainingQuantizer::CheckTensorVec(callParam.nodeName.c_str(), afterOutputs) != RET_OK) {
          return false;
      }
      Tensor *tensor = (*afterOutputs)[0];
      const float *tData = static_cast<const float *>(tensor->GetData());
      size_t shapeSize = tensor->GetElementSize();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->RecordMaxValue(callParam.nodeName, data, this->mCalibrator->GetOutputmDivergInfo());
      return true;
    };
    status = mSession->RunWithCallback(inputs, beforeCallBack, afterCallBack);
    if (status != RET_OK) {
      MS_LOGE("run model failed!");
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS PostTrainingQuantizer::CollectDataFrequency() {
  STATUS status = RET_OK;
  for (size_t i = 0; i < mCalibrator->GetBatchNum(); i++) {
    // TODO when model has inputs count > 1
    // get input tensor
    vector<Tensor *> inputs = mSession->GetInput();
    if (inputs.size() > 1) {
      MS_LOGE("model's input tensor size %zu > 1.", inputs.size());
      return RET_ERROR;
    }
    status = mCalibrator->GenerateInputData(i, inputs.front());
    if (status != RET_OK) {
      MS_LOGE("generate input data from images failed!");
      return RET_ERROR;
    }
    TensorCallBack beforeCallBack = [&](std::vector<Tensor *> *beforeInputs, std::vector<Tensor *> *beforeOutputs,
                                        const CallBackParam &callParam) {
	  if (PostTrainingQuantizer::CheckTensorVec(callParam.nodeName.c_str(), beforeInputs) != RET_OK) {
         return false;
	  }
      Tensor *tensor = (*beforeInputs)[0];
      const float *tData = static_cast<const float *>(tensor->GetData());
      size_t shapeSize = tensor->GetElementSize();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->UpdateDataFrequency(callParam.nodeName, data, tensor->GetDims(),
                                             this->mCalibrator->GetInputmDivergInfo());
      return true;
    };

    TensorCallBack afterCallBack = [&](std::vector<Tensor *> *afterInputs, std::vector<Tensor *> *afterOutputs,
                                       const CallBackParam &callParam) {
      if (PostTrainingQuantizer::CheckTensorVec(callParam.nodeName.c_str(), afterOutputs) != RET_OK) {
        return false;
      }
      Tensor *tensor = (*afterOutputs)[0];
      const float *tData = static_cast<const float *>(tensor->GetData());
      size_t shapeSize = tensor->GetElementSize();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->UpdateDataFrequency(callParam.nodeName, data, tensor->GetDims(),
                                             this->mCalibrator->GetOutputmDivergInfo());
      return true;
    };
    status = mSession->RunWithCallback(inputs, beforeCallBack, afterCallBack);
    if (status != RET_OK) {
      MS_LOGE("run model failed!");
      return RET_ERROR;
    }
  }

  return RET_OK;
}

STATUS PostTrainingQuantizer::ComputeThreshold() { return this->mCalibrator->ComputeThreshold(); }

STATUS PostTrainingQuantizer::DoQuantize() {
  MS_LOGI("start to parse config file");
  STATUS status = PreProcess();
  if (status != RET_OK) {
    MS_LOGE("do pre process failed!");
    return status;
  }
  MS_LOGI("start create session");
  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = GraphDef::Pack(builder, graphDefT);
  builder.Finish(offset);
  size_t size = builder.GetSize();
  auto *content = reinterpret_cast<const char *>(builder.GetBufferPointer());
  if (content == nullptr) {
    MS_LOGE("GetBufferPointer nullptr");
    return RET_ERROR;
  }
  Context ctx;
  ctx.deviceCtx.type = DT_CPU;
  ctx.threadNum = mCalibrator->GetThreadNum();
  ctx.cpuBindMode = MID_CPU;
  mSession = CreateSession(content, size, ctx);
  if (mSession == nullptr) {
    MS_LOGE("create session failed!");
    return RET_ERROR;
  }
  MS_LOGI("start to update divergence's max value");
  status = DoInference();
  if (status != RET_OK) {
    return status;
  }
  MS_LOGI("start to update divergence's interval");
  status = UpdateDivergInverval();
  if (status != RET_OK) {
    return status;
  }
  MS_LOGI("start to collect data's distribution");
  status = CollectDataFrequency();
  if (status != RET_OK) {
    return status;
  }
  MS_LOGI("compute the best threshold");
  status = ComputeThreshold();
  if (status != RET_OK) {
    return status;
  }
  MS_LOGI("start to generate quant param and quantize tensor's data");
  status = QuantNode();
  if (status != RET_OK) {
    return status;
  }
  return RET_OK;
}
}  // namespace quant
}  // namespace predict
}  // namespace mindspore
