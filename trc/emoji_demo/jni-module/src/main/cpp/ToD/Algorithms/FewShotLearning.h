/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_FEWSHOTLEARNING_H
#define TOD_ALGORITHMS_FEWSHOTLEARNING_H

#include <list>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Core/Common.h"
#include "Core/Conf.h"
#include "Core/ToDGenericValue.h"
#include "DistanceHelper.h"
#include "Embeddings.h"
#include "ToDAlgorithm.h"

class FewShotLearning : public ToDAlgorithm {
public:
    ToDResults* EvalLoop(std::string folder, std::string filename) override = 0;
    void TrainLoop(std::string folder, std::string filename) override = 0;
    ToDResults* Calc(std::string folder, std::string filename) override = 0;
    static std::vector<float> SumEmbeddings(const std::string& datasetPath, const std::vector<std::string>& filenames);

protected:
    explicit FewShotLearning(ToDConf *inConf) : ToDAlgorithm(inConf) {}
    ~FewShotLearning() = default;
};

#endif  // TOD_ALGORITHMS_FEWSHOTLEARNING_H
