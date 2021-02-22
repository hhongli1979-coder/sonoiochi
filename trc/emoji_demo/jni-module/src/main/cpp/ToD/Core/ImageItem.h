/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_IMAGEITEM_H
#define TOD_CORE_IMAGEITEM_H

#include <string>
#include <vector>

#include "Core/Common.h"

class ImageItem {
public:
    ImageItem() = default;
    ~ImageItem() = default;

    void setBoundingBox(const std::vector<float>& boundingBox);

    void setConfidence(float confidence);

    void setLandmark(const std::vector<float>& landmark);

    void SetFaceEmbedding(const std::vector<float>& faccEmbedding);

    void setQuality(float quality);

    void SetOriginalImageFileName(const std::string& originalImageFileName);

    void SetFaceFileName(const std::string& faceFileName);

    const std::vector<float>& GetBoundingBox() const;

    float GetConfidence() const;

    const std::vector<float>& GetLandmark() const;

    float GetQuality() const;

private:
    std::vector<float> boundingBox {};
    float confidence {0};
    std::vector<float> landmark {};
    std::vector<float> faceEmbedding {};
    float quality {0};
    std::string originalImageFileName {};
    std::string faceFileName {};
    std::vector<std::string> labels {};
};

#endif  // TOD_CORE_IMAGEITEM_H
