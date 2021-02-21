/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_CATEGORYHELPER_H_
#define TOD_CORE_CATEGORYHELPER_H_

#include <sstream>
#include <string>
#include <vector>

#include "Algorithms/FaceEmbedding.h"
#include "FileHelper.h"

const int kQuantityIndex = 1;
const int kThresholdIndex = 2;
const int kLabelIndex = 3;


class CategoryHelper {
public:
    void LoadFile(const std::string &fileName);

    std::vector<std::vector<float>>& GetCentroids()
    {
        return centroids;
    }

    std::vector<int>& GetQuantities()
    {
        return quantities;
    }

    std::vector<float>& GetThresholds()
    {
        return thresholds;
    }

    std::vector<std::string>& GetLabels()
    {
        return labels;
    }

private:
    std::vector<std::vector<float>> centroids;
    std::vector<int> quantities;
    std::vector<float> thresholds;
    std::vector<std::string> labels;
};

#endif  // TOD_CORE_CATEGORYHELPER_H_
