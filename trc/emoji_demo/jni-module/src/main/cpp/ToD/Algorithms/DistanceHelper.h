/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_DISTANCEHELPER_H
#define TOD_ALGORITHMS_DISTANCEHELPER_H

#include <vector>

class DistanceHelper {
public:
    static float CosineSimilarity(std::vector<float> vecA, std::vector<float> vecB)
    {
        float dot = 0.0;
        float denomA = 0.0;
        float denomB = 0.0;
        for (unsigned int i = 0u; i < vecA.size(); ++i) {
            dot += vecA[i] * vecB[i];
            denomA += vecA[i] * vecA[i];
            denomB += vecB[i] * vecB[i];
        }

        return dot / (sqrt(denomA) * sqrt(denomB));
    }

    static void Normalize(float* vecA, int length)
    {
        float dot = 0.0;
        for (unsigned int i = 0u; i < length; ++i) {
            dot += vecA[i] * vecA[i];
        }
        float norma = sqrt(dot);
        for (unsigned int i = 0u; i < length; ++i) {
            vecA[i] /= norma;
        }
    }
};

#endif  // TOD_ALGORITHMS_DISTANCEHELPER_H
