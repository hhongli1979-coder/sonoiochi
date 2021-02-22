/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "ImageItem.h"

void ImageItem::setBoundingBox(const std::vector<float>& boundingBox)
{
    this->boundingBox = boundingBox;
}

void ImageItem::setConfidence(float confidence)
{
    this->confidence = confidence;
}

void ImageItem::setLandmark(const std::vector<float>& landmark)
{
    this->landmark = landmark;
}

void ImageItem::SetFaceEmbedding(const std::vector<float>& faccEmbedding)
{
    this->faceEmbedding = faccEmbedding;
}

void ImageItem::setQuality(float quality)
{
    this->quality = quality;
}

void ImageItem::SetOriginalImageFileName(const std::string& originalImageFileName)
{
    this->originalImageFileName = originalImageFileName;
}

void ImageItem::SetFaceFileName(const std::string& faceFileName)
{
    this->faceFileName = faceFileName;
}

const std::vector<float>& ImageItem::GetBoundingBox() const
{
    return boundingBox;
}

float ImageItem::GetConfidence() const
{
    return confidence;
}

const std::vector<float>& ImageItem::GetLandmark() const
{
    return landmark;
}

float ImageItem::GetQuality() const
{
    return quality;
}
