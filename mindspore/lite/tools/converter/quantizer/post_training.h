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
#include "schema/inner/ms_generated.h"
#include "../proto/post_training/post_training.pb.h"
#include "include/tensor.h"
#include "include/session.h"
#include "quantizer.h"
#include "../converter.h"

namespace mindspore {
namespace predict {
inline namespace quant {
class Calibrator;

struct MaxMin{
public:
    float min;
    float max;
};

class PostTrainingQuantizer : public Quantizer {
  public:

    PostTrainingQuantizer(GraphDefT *graph, std::string path, std::string bitNum);

    ~PostTrainingQuantizer() = default;

    STATUS DoQuantize();

    size_t bitNum;
  private:
    std::unique_ptr<Calibrator> mCalibrator;

    std::shared_ptr<Session>    mSession;
    
    STATUS PreProcess();

    STATUS CheckTensorVec(std::string nodeName, std::vector<Tensor *>* tensorVec) const;

    STATUS DoInference();

    STATUS UpdateDivergInverval();

    STATUS CollectDataFrequency();

    STATUS ComputeThreshold();

    STATUS QuantNode();

    STATUS reformatConvWeight(GraphDefT *graph);

    STATUS DoQuant(double scale, int32_t zeropoint, struct MaxMin* maxMin, TensorDefT *data);

    STATUS DoWeightQuant(OpDefT *node, TensorDefT *weight);

    STATUS DoBiasQuant(TensorDefT *input, TensorDefT *weight, TensorDefT *bias);
};

struct DivergInfo;

class Calibrator {
  public:
    explicit Calibrator(std::string path, size_t quantSize);

    ~Calibrator() = default;
    
    STATUS ReadProtoTxt();

    STATUS CollectImages();
    
    STATUS GenerateInputData(const int index, Tensor *tensor) const;

    const size_t GetBatchNum() const { return mImages.size(); }

    const uint32_t GetThreadNum() const { return mParam->thread_num(); }

    STATUS AddQuantizedOp(OpDefT *node);

    STATUS RecordMaxValue(std::string opName, std::vector<float> data,
                          std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);

    STATUS UpdateDivergInverval(std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);

    STATUS UpdateDataFrequency(std::string opName,
                               std::vector<float> data,
                               std::vector<int64_t> shape,
                               std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);
    void Dump();

    STATUS ComputeThreshold();

    std::unordered_map<OpDefT*, float> GetResult(std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* mDivergInfo);

    std::unordered_map<OpDefT*, int32_t > GetZeropoint(std::unordered_map<std::string,std::unique_ptr<DivergInfo>>* mDivergInfo);

    std::map<OpDefT *,  mindspore::predict::quant::MaxMin> GetMinMax(std::unordered_map<std::string,
                                                                     std::unique_ptr<DivergInfo>>* mDivergInfo);

    std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* GetInputmDivergInfo();

    std::unordered_map<std::string, std::unique_ptr<DivergInfo>>* GetOutputmDivergInfo();

private:
    std::vector<std::string>     mImages;

    std::string                  mConfigPath;

    std::unique_ptr<ConfigParam> mParam;

    std::unordered_map<std::string,
            std::unique_ptr<DivergInfo>> input_mDivergInfo;

    std::unordered_map<std::string,
            std::unique_ptr<DivergInfo>> output_mDivergInfo;

    size_t bitNum;

    void AddImage(std::string file);
};
} // namespace quant
} // namespace predict
} //namespace mindspore
#endif //POSTRAINING_QUANTIZER_H
