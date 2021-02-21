/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "CategoryHelper.h"

void CategoryHelper::LoadFile(const std::string &fileName)
{
    std::vector<std::string> lines = FileHelper::GetInstance().ReadFile(fileName);
    for (auto line : lines) {
        const std::regex hash("#");
        std::vector<std::string> hashValues {
            std::sregex_token_iterator(line.begin(), line.end(), hash, -1),
            std::sregex_token_iterator()
        };
        const std::regex comma(",");
        std::vector<std::string> values {
            std::sregex_token_iterator(hashValues[0].begin(), hashValues[0].end(), comma, -1),
            std::sregex_token_iterator()
        };
        std::vector<float> centroid;
        centroid.reserve(values.size());
        for (const auto& value : values) {
            centroid.push_back(::atof(value.c_str()));
        }

        centroids.push_back(centroid);
        quantities.push_back(::atoi(hashValues[kQuantityIndex].c_str()));
        thresholds.push_back(::atof(hashValues[kThresholdIndex].c_str()));
        labels.push_back(hashValues[kLabelIndex]);
    }
}
