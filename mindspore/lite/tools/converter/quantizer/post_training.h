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

#ifndef POSTRAINING_QUANTIZER_H
#define POSTRAINING_QUANTIZER_H

#include <float.h>
#include "mindspore/lite/src/lite_session.h"
//#include "schema/inner/ms_generated.h"
//#include "include/tensor.h"
#include "include/lite_session.h"
#include "quantizer.h"
#include "../converter.h"

namespace mindspore {
namespace lite {
inline namespace quant {
class Calibrator;

struct MaxMin{
public:
    float min;
    float max;
};

enum ImageFormat {
  RGB = 0,
  GRAY = 1,
  BGR = 2,
};

struct ConfigParam {
//  ImageFormat imageFormat;
  std::string image_path;
  uint32_t batch_count;
  uint32_t thread_num;
};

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

class PostTrainingQuantizer : public Quantizer {
  public:

    PostTrainingQuantizer(FuncGraphPtr graph, std::string path, std::string bitNum);

    ~PostTrainingQuantizer() = default;

    STATUS DoQuantize();

    size_t bitNum;
  private:
    std::unique_ptr<Calibrator> mCalibrator;

    session::LiteSession *    mSession;
    
    STATUS PreProcess();

    STATUS CheckTensorVec(std::string nodeName, std::vector<Tensor *>* tensorVec) const;

    STATUS DoInference();

    STATUS UpdateDivergInverval();

    STATUS CollectDataFrequency();

    STATUS ComputeThreshold();

    STATUS QuantNode();

//    STATUS reformatConvWeight(GraphDefT *graph);

    STATUS DoQuantInput(double scale, int32_t zeropoint, struct MaxMin* maxMin, PrimitivePtr p);
    STATUS DoQuantOutput(double scale, int32_t zeropoint, struct MaxMin* maxMin, PrimitivePtr p);

    STATUS DoWeightQuant(AnfNodePtr node);

    STATUS DoBiasQuant(PrimitivePtr p, AnfNodePtr weight, AnfNodePtr bias);
};

struct DivergInfo;

class Calibrator {
  public:
    explicit Calibrator(std::string path, size_t quantSize);

    ~Calibrator() = default;
    
    STATUS ReadProtoTxt();

    STATUS CollectImages();
    
    STATUS GenerateInputData(const int index, tensor::MSTensor *tensor) const;

    const size_t GetBatchNum() const { return mImages.size(); }

    const uint32_t GetThreadNum() const { return mParam.thread_num; }

    STATUS AddQuantizedOp(CNodePtr node);

    STATUS RecordMaxValue(std::string opName, std::vector<float> data,
                          std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);

    STATUS UpdateDivergInverval(std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);

    STATUS UpdateDataFrequency(std::string opName,
                               std::vector<float> data,
                               std::vector<int64_t> shape,
                               std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);
    void Dump();

    STATUS ComputeThreshold();

    std::unordered_map<CNodePtr, float> GetResult(std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);

    std::unordered_map<CNodePtr, int32_t > GetZeropoint(std::unordered_map<std::string,std::unique_ptr<DivergInfo>>* mDivergInfo);

    std::map<CNodePtr, MaxMin> GetMinMax(std::unordered_map<std::string,
                                                                     std::unique_ptr<DivergInfo>>* mDivergInfo);

    std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* GetInputmDivergInfo();

    std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* GetOutputmDivergInfo();

private:
    std::vector<std::string>     mImages;

    std::string                  mConfigPath;

    ConfigParam mParam;

    std::unordered_map<std::string,
            std::unique_ptr<DivergInfo>> input_mDivergInfo;

    std::unordered_map<std::string,
            std::unique_ptr<DivergInfo>> output_mDivergInfo;

    size_t bitNum;

    void AddImage(std::string file);
};
} // namespace quant
} // namespace lite
} //namespace mindspore
#endif //POSTRAINING_QUANTIZER_H
