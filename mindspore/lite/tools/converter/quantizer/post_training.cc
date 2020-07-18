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
#include <mindspore/lite/tools/converter/anf_to_fb/anf_to_fb.h>
#include "mindspore/lite/schema/inner/model_generated.h"
#include "post_training.h"
#include "google/protobuf/io/zero_copy_stream_impl.h"
#include "google/protobuf/text_format.h"
//#include "opencv2/core.hpp"
//#include "opencv2/imgcodecs.hpp"
//#include "opencv2/imgproc/imgproc.hpp"
#include "quantize_util.h"
#include "common/common.h"
#include "utils/log_adapter.h"
#include "securec/include/securec.h"
#include "../common/tensor_util.h"
#include "common/file_utils.h"

using std::string;
using std::vector;
std::string kQuantInputScale = "quant_input_scale";
std::string kQuantInputZeroPoint = "quant_input_zeroPoint";
std::string kQuantInputMin = "quant_input_min";
std::string kQuantInputMax = "quant_input_max";
std::string kQuantInputNarrowRange = "quant_input_narrowRange";
std::string kQuantInputBitNum = "quant_input_bitNum";

std::string kQuantOutputScale = "quant_output_scale";
std::string kQuantOutputZeroPoint = "quant_output_zeroPoint";
std::string kQuantOutputMin = "quant_output_min";
std::string kQuantOutputMax = "quant_output_max";
std::string kQuantOutputNarrowRange = "quant_output_narrowRange";
std::string kQuantOutputBitNum = "quant_output_bitNum";

std::string kQuantType = "QuantType";
std::string kInputTensorDataType = "InputTensorDataType";

namespace mindspore {
namespace lite {
namespace quant {

struct DivergInfo {
  std::vector<float> mHistogram;
  CNodePtr mOp;
  int mBinNum;
  float mInterval = 0;
  float mMax;
  float mMin;
  int mBestT = 0;
  size_t bitNum;
  int quantMax{127};
  int quantMin{-128};
  DivergInfo(CNodePtr op, int numBin, size_t bitNum, int quantMax = 127, int quantMin=-128) {
    this->mOp = op;
    this->mBinNum = numBin;
    this->bitNum = bitNum;
    mHistogram.resize(mBinNum);
    mMax = FLT_MIN;
    mMin = FLT_MAX;
    this->quantMax = quantMax;
    this->quantMin = quantMin;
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

STATUS UpdateHistogram(std::vector<float> data, std::vector<int> shape) {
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
    MS_LOG(INFO) << "Print node " << GetCNodeFuncName(mOp) << " histogram";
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
    return RET_OK;
  }

  std::pair<CNodePtr, float> GetScale() {
    float max = ((static_cast<float>(this->mBestT) + 0.5f) * this->mInterval) + this->mMin;
    float min = this->mMin;
    MS_ASSERT(quantMax - quantMin != 0);
    double scale = (max - min) / (quantMax - quantMin);
    MS_ASSERT(scale != 0);
    return std::make_pair(this->mOp, scale);
  }

  std::pair<CNodePtr, int32_t> GetZeropoint() {
    float max = ((static_cast<float>(this->mBestT) + 0.5f) * this->mInterval) + this->mMin;
    float min = this->mMin;
    MS_ASSERT(quantMax - quantMin != 0);
    double scale = (max - min) / (quantMax - quantMin);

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
std::unordered_map<CNodePtr, float> Calibrator::GetResult(std::unordered_map<std::string,
                                                          std::unique_ptr<DivergInfo>>* mDivergInfo) {
  std::unordered_map<CNodePtr, float> result;
  for (auto iter = mDivergInfo->begin(); iter != mDivergInfo->end(); iter++) {
    DivergInfo *info = iter->second.get();
    info->bitNum = 8;
    auto item = info->GetScale();
    result.insert(item);
  }
  return result;
}
std::unordered_map<CNodePtr, int32_t > Calibrator::GetZeropoint(std::unordered_map<std::string,
                                                                std::unique_ptr<DivergInfo>> *mDivergInfo) {
  std::unordered_map<CNodePtr, int32_t > result;
  for (auto iter = mDivergInfo->begin(); iter != mDivergInfo->end(); iter++) {
      DivergInfo *info = iter->second.get();
      auto zeropoint  = info->GetZeropoint();
      result.insert(zeropoint);
  }
  return result;
}

std::map<CNodePtr, MaxMin> Calibrator::GetMinMax(std::unordered_map<std::string,
                                                                            std::unique_ptr<DivergInfo>> *mDivergInfo) {
    std::map<CNodePtr, MaxMin > result;
    for (auto iter = mDivergInfo->begin(); iter != mDivergInfo->end(); iter++) {
        DivergInfo *info = iter->second.get();
        mindspore::lite::quant::MaxMin input_maxmin;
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

STATUS Calibrator::UpdateDataFrequency(std::string opName, vector<float> data, vector<int> shape,
                                       std::unordered_map<std::string,std::unique_ptr<DivergInfo>>* mDivergInfo) {
  auto got = (*mDivergInfo).find(opName);
  if (got != (*mDivergInfo).end()) {
    ((*got).second)->UpdateHistogram(data, shape);
  }
  return RET_OK;
}

STATUS Calibrator::AddQuantizedOp(CNodePtr node) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "To be quantized node is null";
    return RET_ERROR;
  }
  string node_name = GetCNodeFuncName(node);
  std::unique_ptr<DivergInfo> input_diverg = std::unique_ptr<DivergInfo>(new DivergInfo(node, 2048, bitNum, quantMax, quantMin));
  std::unique_ptr<DivergInfo> output_diverg = std::unique_ptr<DivergInfo>(new DivergInfo(node, 2048, bitNum, quantMax, quantMin));

  input_mDivergInfo.insert(std::make_pair<string, std::unique_ptr<DivergInfo>>(string(node_name),
                           std::move(input_diverg)));
  output_mDivergInfo.insert(std::make_pair<string, std::unique_ptr<DivergInfo>>(string(node_name),
                            std::move(output_diverg)));
  return RET_OK;
}

void Calibrator::AddImage(const string file) {
  auto exist = [](const string file) {
    struct stat buf;
    return stat(file.c_str(), &buf) == 0;
  };
  if (exist(file)) {
    MS_LOG(INFO) << "load image: " << file;
    this->mImages.push_back(file);
  } else {
    MS_LOG(WARNING) << "Invaild image file path: " << file;
  }
}

STATUS Calibrator::GenerateInputData(const int index, tensor::MSTensor *tensor) const {
  string path = mImages[index];
  MS_LOG(INFO) << "read image: " << path;
  char *input_list = (char *)path.data();
  size_t size;
  char *binBuf = ReadFile(input_list, &size);
//  auto *rawinputDatas = reinterpret_cast<const float *>(binBuf);
//  auto mobilenet_input = const_cast<float *>(rawinputDatas);
  auto data = tensor->MutableData();
  memcpy(data, binBuf, size);

//  tensor->SetData(mobilenet_input);
  return RET_OK;
}

STATUS Calibrator::CollectImages() {
  // check image file path
  DIR *root = opendir(mParam.image_path.c_str());
  if (root == nullptr) {
    MS_LOG(ERROR) << "invalid image path: " << mParam.image_path;
    return RET_PARAM_INVALID;
  }
  struct dirent *imageDir = readdir(root);
  int count = 0;
  while (imageDir != nullptr) {
    if (imageDir->d_name[0] != '.') {
      const std::string fileName = mParam.image_path + "/" + imageDir->d_name;
      if (mParam.batch_count == 0) {
        this->AddImage(fileName);
        count++;
      } else if (count < mParam.batch_count) {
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
    MS_LOG(ERROR) << "invalid config path!";
    return RET_PARAM_INVALID;
  }
  // check whether config file path is valid
  char *resolvedPath = new (std::nothrow) char[PATH_MAX]{0};
  if (resolvedPath == nullptr) {
    MS_LOG(ERROR) << "New an object failed.";
    return RET_ERROR;
  }
  if (nullptr != realpath(mConfigPath.c_str(), resolvedPath)) {
    mConfigPath = string(resolvedPath);
  }
  std::ifstream fs(mConfigPath.c_str(), std::ifstream::in);
  if (!fs.is_open()) {
    MS_LOG(ERROR) << "config proto file %s open failed: " << mConfigPath;
    delete [] resolvedPath;
    return RET_PARAM_INVALID;
  }
  std::string line;
  while(std::getline(fs, line)) {
    auto index = line.find("=");
    if (index == std::string::npos) {
      MS_LOG(ERROR) << "the config file is invalid, can not find '=', please check";
      delete [] resolvedPath;
      return RET_PARAM_INVALID;
    }
    auto key = line.substr(0, index);
    auto value = line.substr(index+1);
    if (key == "image_path") {
      mParam.image_path = value;
    } else if (key == "batch_count") {
      mParam.batch_count = std::stoul(value);
    } else if (key == "thread_num") {
      mParam.thread_num = std::stoul(value);
    }else {
      MS_LOG(WARNING) << "unsupported parameter";
    }
  }
  MS_LOG(INFO) << "image_path: "  << mParam.image_path
               << "batch_count: " << mParam.batch_count
               << "thread_num: "  << mParam.thread_num;

  delete [] resolvedPath;
  fs.close();
  return RET_OK;
}

Calibrator::Calibrator(string path, size_t bitNum, int quantMax, int quantMin) : mConfigPath(path), bitNum(bitNum), quantMax(quantMax), quantMin(quantMin) {}

PostTrainingQuantizer::PostTrainingQuantizer(FuncGraphPtr graph, string path, int bitNum, TypeId targetType) : Quantizer(graph) {
  this->bitNum = bitNum;
  mCalibrator = std::unique_ptr<Calibrator>(new Calibrator(path, this->bitNum, quantMax, quantMin));
  if (mCalibrator == nullptr) {
    MS_LOG(ERROR) << "creat calibrator failed!";
    return;
  }
  this->targetType = targetType;
  if (targetType == kNumberTypeInt8) {
    quantMax = (1 << (this->bitNum - 1)) - 1; // 127
    quantMin = -(1 << (this->bitNum - 1)); // -128
  } else if (targetType == kNumberTypeUInt8) {
    quantMax = (1 << this->bitNum) - 1;  // 255
    quantMin = 0;
  } else {
    MS_LOG(ERROR) << "unsupported quant value type: " << targetType;
  }
}

STATUS PostTrainingQuantizer::DoQuantInput(double scale, int zeropoint, struct MaxMin* maxMin, PrimitivePtr p) {
  auto valuePtr = p->GetAttr(kQuantInputScale);
  if (valuePtr != nullptr) {
    return RET_OK;
  }

  p->AddAttr(kQuantInputScale, MakeValue(scale));
  p->AddAttr(kQuantInputZeroPoint, MakeValue(zeropoint));
  p->AddAttr(kQuantInputMin, MakeValue(maxMin->min));
  p->AddAttr(kQuantInputMax, MakeValue(maxMin->max));
  p->AddAttr(kQuantInputNarrowRange, MakeValue(false));
  p->AddAttr(kQuantInputBitNum, MakeValue(bitNum));
//  p->AddAttr("quant_input_dataType", MakeValue((int)DataType_DT_FLOAT));
  return RET_OK;
}

STATUS PostTrainingQuantizer::DoQuantOutput(double scale, int zeropoint, struct MaxMin* maxMin, PrimitivePtr p) {
  auto valuePtr = p->GetAttr(kQuantOutputScale);
  if (valuePtr != nullptr) {
    return RET_OK;
  }

  p->AddAttr(kQuantOutputScale, MakeValue(scale));
  p->AddAttr(kQuantOutputZeroPoint, MakeValue(zeropoint));
  p->AddAttr(kQuantOutputMin, MakeValue(maxMin->min));
  p->AddAttr(kQuantOutputMax, MakeValue(maxMin->max));
  p->AddAttr(kQuantOutputNarrowRange, MakeValue(false));
  p->AddAttr(kQuantOutputBitNum, MakeValue(bitNum));
//  p->AddAttr("quant_output_dataType", MakeValue((int)DataType_DT_FLOAT));
  return RET_OK;
}

STATUS PostTrainingQuantizer::DoWeightQuant(AnfNodePtr node) {
//  const vector<int> dims = filter->dims;
  //perlayer
  if (!node->isa<Parameter>()) {
    MS_LOG(ERROR) << "not a parameter";
    return RET_PARAM_INVALID;
  }
  auto parameter = std::dynamic_pointer_cast<Parameter>(node);
  ParamValueLitePtr paramValue = std::dynamic_pointer_cast<ParamValueLite>(parameter->default_param());
  auto status = QuantFilter(paramValue, QuantType_PostTraining, bitNum);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "QuantFilter failed: " << status;
    return status;
  }
  return RET_OK;
}

STATUS PostTrainingQuantizer::DoBiasQuant(PrimitivePtr input, AnfNodePtr weight, AnfNodePtr bias) {
  if (input == nullptr || weight == nullptr || bias == nullptr) {
    MS_LOG(ERROR) << "null pointer!";
    return RET_NULL_PTR;
  }

  ParameterPtr weightParameterPtr = std::dynamic_pointer_cast<Parameter>(weight);
  auto default_param = weightParameterPtr->default_param();
  auto weight_param = std::dynamic_pointer_cast<ParamValueLite>(default_param);
//  std::vector<std::unique_ptr<mindspore::QuantParamT>> weight_quant_params = weight_param->get_quant_params();

  ParameterPtr biasParameterPtr = std::dynamic_pointer_cast<Parameter>(bias);
  auto bias_default_param = biasParameterPtr->default_param();
  auto bias_param = std::dynamic_pointer_cast<ParamValueLite>(bias_default_param);


  vector<double> inputScales;
  vector<double> filterScales;
  vector<double> biasScales;
  size_t sizeX = 1;
  for (size_t i = 0; i < sizeX; i++) {
    auto valuePtr = input->GetAttr(kQuantInputScale);
    auto scale = GetValue<double>(valuePtr);
    inputScales.emplace_back(scale);
  }
  size_t sizeY = weight_param->quant_param().size();
  if (sizeX != sizeY) {
    if (sizeX > 1 && sizeY > 1) {
      MS_LOG(ERROR) << "input and filter's scale count cannot match!";
      return RET_ERROR;
    }
  }
  for (size_t i = 0; i < sizeY; i++) {
    auto scale = weight_param->quant_param()[i]->scale;
    filterScales.push_back(scale);
  }
  size_t size = std::max(sizeX, sizeY);
  for (size_t i = 0; i < size; i++) {
    auto scaleX = sizeX > 1 ? inputScales[i] : inputScales[0];
    auto scaleY = sizeY > 1 ? filterScales[i] : filterScales[0];
    biasScales.push_back(scaleX * scaleY);
  }
  MS_ASSERT(!biasScales.empty());
  auto shapes = bias_param->tensor_shape();
  size_t bShapeSize = 1;
  for (auto val : shapes) {
    bShapeSize *= val;
  }
  // set bias quant param
  bias_param->quant_param().clear();
  for (size_t i = 0; i < biasScales.size(); i++) {
    std::unique_ptr<AnfQuantParam> param(new (std::nothrow) AnfQuantParam());
    param->scale = biasScales[i];
    param->zeroPoint = 0;
    bias_param->quant_param().emplace_back(std::move(param));
  }
  // quant bias data
  int32_t *qDatas = new (std::nothrow) int32_t[bShapeSize];
  if (qDatas == nullptr) {
    MS_LOG(ERROR) << "null pointer dereferencing.";
    return RET_NULL_PTR;
  }
  float *rawDatas = (float *)(bias_param->tensor_addr());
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
  auto ret = memcpy_s(bias_param->tensor_addr(), bShapeSize * sizeof(int32_t), qDatas, bShapeSize * sizeof(int32_t));
  if (ret != EOK) {
    MS_LOG(ERROR) << "memcpy_s failed.";
    return RET_ERROR;
  }
  delete[] qDatas;
  bias_param->set_tensor_type(kNumberTypeInt32);
  return RET_OK;
}

//  TODO
//STATUS PostTrainingQuantizer::reformatConvWeight(GraphDefT *graph) {
//   for (auto &subGraph : graphDefT->subgraphs) {
//      for (auto iter = subGraph->nodes.begin(); iter != subGraph->nodes.end(); iter++) {
//          OpDefT *node = (*iter).get();
//          bool isConv = false;
//          kTransFilterType tansType;
//          if ((*node).attr.type == OpT_Conv2D) {
//              tansType = kKCHW2HWCK;
//              isConv = true;
//          }
//          else if ((*node).attr.type == OpT_DepthwiseConv2D) {
//              tansType = kCKHW2HWCK;
//              isConv = true;
//          }
//          if (isConv) {
//              auto status =  TransFilterFormat<uint8_t>(&(*subGraph.get()->allTensors.at(node->inputIndex[1])),
//                                                        tansType);
//              if (status != RET_OK) {
//                  return status;
//              }
//              TensorDefT *weight = subGraph->allTensors.at(node->inputIndex[1]).get();
//              weight->format = Format_HWCK;
//              PostBitPack(weight, bitNum);
//          }
//      }
//  }
//}

STATUS PostTrainingQuantizer::QuantNode() {
  auto inputMinMax = this->mCalibrator->GetMinMax(this->mCalibrator->GetInputmDivergInfo());
  auto inputQNodes = this->mCalibrator->GetResult(this->mCalibrator->GetInputmDivergInfo());
  auto inputZeropoint = this->mCalibrator->GetZeropoint(this->mCalibrator->GetInputmDivergInfo());

  auto outputMinMax = this->mCalibrator->GetMinMax(this->mCalibrator->GetOutputmDivergInfo());
  auto outputQNodes = this->mCalibrator->GetResult(this->mCalibrator->GetOutputmDivergInfo());
  auto outputZeropoint = this->mCalibrator->GetZeropoint(this->mCalibrator->GetOutputmDivergInfo());

  auto cnodes = funcGraph->GetOrderedCnodes();
  for (auto &cnode : cnodes) {
    PrimitivePtr p = GetCNodePrimitive(cnode);
    if (inputQNodes.find(cnode) == inputQNodes.end()) {
      p->AddAttr(kQuantType, MakeValue((int)QuantType_QUANT_NONE));
      continue;
    }
    auto inputVec = cnode->inputs();
    auto opName = GetCNodeFuncName(cnode);
    MS_LOG(INFO) << "OpName: " << opName;
    if (inputVec.size() <= 3 && opName != "Conv2D" && opName != "DepthwiseConv2D") {
      //int32_t qnodeOutputZeropoint = outputZeropoint[cnode];
      p->AddAttr(kInputTensorDataType, MakeValue((int)targetType));
    } else {
      // do input quant
      double scale = inputQNodes[cnode];
      int32_t convInputzeropoint = inputZeropoint[cnode];
      DoQuantInput(scale, convInputzeropoint, &inputMinMax[cnode], p);
      // do weight quant
      auto weight = cnode->input(2);
      DoWeightQuant(weight);
      // do bias quant
      if (cnode->inputs().size() == 4) {
        auto bias = cnode->input(3);
        DoBiasQuant(p, weight, bias);
      }
    }
    //do output quant
    double OutputScale = outputQNodes[cnode];
    int32_t OutputZeropoint = outputZeropoint[cnode];
    DoQuantOutput(OutputScale, OutputZeropoint, &outputMinMax[cnode], p);
    p->AddAttr(kQuantType, MakeValue((int)QuantType_PostTraining));
  }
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
    MS_LOG(ERROR) << "calibrator is null!";
    return RET_ERROR;
  }
  // 1. generate config param
  STATUS status = mCalibrator->ReadProtoTxt();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "read proto text failed!";
    return status;
  }
  // 2. collect image files
  status = mCalibrator->CollectImages();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "collect images failed!";
    return status;
  }
  // 3. collect to be quantized operators
  // TODO from user input
  QuantStrategy strategy(10);
  auto cnodes = funcGraph->GetOrderedCnodes();
  for (auto cnode : cnodes) {
    AnfNodePtr anf = std::dynamic_pointer_cast<AnfNode>(cnode);
    if (strategy.CanOpPostQuantized(anf)) {
      MS_LOG(INFO) << "node: " << GetCNodeFuncName(cnode) << " will be quantized";
      mCalibrator->AddQuantizedOp(cnode);
    }
  }
  return RET_OK;
}

STATUS PostTrainingQuantizer::CheckTensorVec(std::string nodeName, std::vector<tensor::Tensor *> &tensorVec) const {
    if (tensorVec.size() < 1) {
        MS_LOG(ERROR) << "node: " << nodeName << " input tensors is 0";
        return RET_ERROR;
    }
    tensor::Tensor *tensor = tensorVec[0];
    if (tensor->data_type() != kNumberTypeFloat) {
      //&& tensor->RefCount() != MSCONST_WEIGHT_REFCOUNT
      MS_LOG(DEBUG) << "node: " << nodeName << " will not quantize";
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
    vector<tensor::MSTensor *> inputs = mSession->GetInputs();
    if (inputs.size() > 1) {
      MS_LOG(ERROR) << "model's input tensor size: " << inputs.size() << " >1";
      return RET_ERROR;
    }
    status = mCalibrator->GenerateInputData(i, inputs.front());
    if (status != RET_OK) {
      MS_LOG(ERROR) << "generate input data from images failed!";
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
    mindspore::kernel::KernelCallBack beforeCallBack =
      [&](std::vector<tensor::Tensor *> beforeInputs, std::vector<tensor::Tensor *> beforeOutputs,
          const mindspore::kernel::CallBackParam &callParam) -> bool {
      if (PostTrainingQuantizer::CheckTensorVec(callParam.name_callback_aram, beforeInputs) != RET_OK) {
          return false;
      }
      auto tensor = beforeInputs[0];
      const float *tData = static_cast<const float *>(tensor->Data());
      size_t shapeSize = tensor->ElementsNum();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->RecordMaxValue(callParam.name_callback_aram, data, this->mCalibrator->GetInputmDivergInfo());
      return true;
    };
    // func
    mindspore::kernel::KernelCallBack afterCallBack =
      [&](std::vector<tensor::Tensor *> afterInputs, std::vector<tensor::Tensor *> afterOutputs,
           const mindspore::kernel::CallBackParam &callParam) -> bool {
      if (PostTrainingQuantizer::CheckTensorVec(callParam.name_callback_aram, afterOutputs) != RET_OK) {
          return false;
      }
      auto tensor = afterOutputs[0];
      const float *tData = static_cast<const float *>(tensor->Data());
      size_t shapeSize = tensor->ElementsNum();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->RecordMaxValue(callParam.name_callback_aram, data, this->mCalibrator->GetOutputmDivergInfo());
      return true;
    };
    status = mSession->RunGraph(beforeCallBack, afterCallBack);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "run model failed!";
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
    vector<tensor::MSTensor *> inputs = mSession->GetInputs();
    if (inputs.size() > 1) {
      MS_LOG(ERROR) << "model's input tensor size: " << inputs.size() <<  " > 1";
      return RET_ERROR;
    }
    status = mCalibrator->GenerateInputData(i, inputs.front());
    if (status != RET_OK) {
      MS_LOG(ERROR) << "generate input data from images failed!";
      return RET_ERROR;
    }

    mindspore::kernel::KernelCallBack beforeCallBack =
      [&](std::vector<tensor::Tensor *> beforeInputs, std::vector<tensor::Tensor *> beforeOutputs,
                                        const mindspore::kernel::CallBackParam &callParam) {
      if (PostTrainingQuantizer::CheckTensorVec(callParam.name_callback_aram, beforeInputs) != RET_OK) {
           return false;
      }
      auto tensor = beforeInputs[0];
      const float *tData = static_cast<const float *>(tensor->Data());
      size_t shapeSize = tensor->ElementsNum();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->UpdateDataFrequency(callParam.name_callback_aram, data, tensor->shape(),
                                             this->mCalibrator->GetInputmDivergInfo());
      return true;
    };

    mindspore::kernel::KernelCallBack afterCallBack =
      [&](std::vector<tensor::Tensor *> afterInputs, std::vector<tensor::Tensor *> afterOutputs,
                                       const mindspore::kernel::CallBackParam &callParam) {
      if (PostTrainingQuantizer::CheckTensorVec(callParam.name_callback_aram, afterOutputs) != RET_OK) {
        return false;
      }
      auto tensor = afterOutputs[0];
      const float *tData = static_cast<const float *>(tensor->Data());
      size_t shapeSize = tensor->ElementsNum();
      vector<float> data(tData, tData + shapeSize);
      this->mCalibrator->UpdateDataFrequency(callParam.name_callback_aram, data, tensor->shape(),
                                             this->mCalibrator->GetOutputmDivergInfo());
      return true;
    };
    status = mSession->RunGraph(beforeCallBack, afterCallBack);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "run model failed!";
      return RET_ERROR;
    }
  }

  return RET_OK;
}

STATUS PostTrainingQuantizer::ComputeThreshold() { return this->mCalibrator->ComputeThreshold(); }

STATUS PostTrainingQuantizer::DoQuantize(FuncGraphPtr funcGraph) {
  MS_LOG(INFO) << "start to parse config file";
  STATUS status = PreProcess();
  if (status != RET_OK) {
    MS_LOG(ERROR) << "do pre process failed!";
    return status;
  }
  MS_LOG(INFO) << "start create session";
  flatbuffers::FlatBufferBuilder builder(1024);
  auto offset = schema::MetaGraph::Pack(builder, RunAnfToFb(funcGraph));
  builder.Finish(offset);
  size_t size = builder.GetSize();
  auto *content = reinterpret_cast<const char *>(builder.GetBufferPointer());
  if (content == nullptr) {
    MS_LOG(ERROR) << "GetBufferPointer nullptr";
    return RET_ERROR;
  }
  auto model = lite::Model::Import(content, size);

  Context ctx;
  ctx.deviceCtx.type = DT_CPU;
  ctx.threadNum = mCalibrator->GetThreadNum();
  ctx.cpuBindMode = MID_CPU;

  mSession = dynamic_cast<mindspore::lite::LiteSession * >(session::LiteSession::CreateSession(&ctx));
  if (mSession == nullptr) {
    MS_LOG(ERROR) << "create session failed!";
    return RET_ERROR;
  }

  auto ret = mSession->CompileGraph(model.get());
  if (ret != lite::RET_OK) {
    MS_LOG(ERROR) << "compile graph error";
  }

  MS_LOG(INFO) << "start to update divergence's max value";
  status = DoInference();
  if (status != RET_OK) {
    return status;
  }
  MS_LOG(INFO) << "start to update divergence's interval";
  status = UpdateDivergInverval();
  if (status != RET_OK) {
    return status;
  }
  MS_LOG(INFO) << "start to collect data's distribution";
  status = CollectDataFrequency();
  if (status != RET_OK) {
    return status;
  }
  MS_LOG(INFO) << "compute the best threshold";
  status = ComputeThreshold();
  if (status != RET_OK) {
    return status;
  }
  MS_LOG(INFO) << "start to generate quant param and quantize tensor's data";
  status = QuantNode();
  if (status != RET_OK) {
    return status;
  }
  return RET_OK;
}
}  // namespace quant
}  // namespace lite
}  // namespace mindspore
