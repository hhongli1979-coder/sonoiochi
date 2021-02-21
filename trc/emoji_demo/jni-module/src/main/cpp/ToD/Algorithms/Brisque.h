/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_BRISQUE_H
#define TOD_ALGORITHMS_BRISQUE_H

#include <cstdint>
#include <string>

#include "Brisque_c.h"
const int BRISQUE_RGB_IMAGE_NOF_CHANNELS = 3;

class Brisque {
    struct svm_model* model;

public:
    explicit Brisque(std::string modelFileNAme) : model(nullptr)
    {
        model = svm_load_model(modelFileNAme.c_str());
    }

    ~Brisque()
    {
        if (model != nullptr) {
            svm_free_and_destroy_model(&model);
        }
    }

    float Calculate(const float* image, int h, int w, int c) const
    {
        float score = -1;
        if (model != nullptr) {
            if (BRISQUE_RGB_IMAGE_NOF_CHANNELS == c) {
                score = BrisqueFrgb(image, h, w, model);
            }
        }
        return score;
    }
};
#endif  // TOD_ALGORITHMS_BRISQUE_H
