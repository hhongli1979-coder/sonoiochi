/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_FACEEMBEDDING_H
#define TOD_ALGORITHMS_FACEEMBEDDING_H

#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "Core/Common.h"
#include "Core/Conf.h"
#include "Core/ImageItem.h"
#include "Core/MSLiteAdapter.h"
#include "Core/Statistics.h"
#include "Core/ToDGenericValue.h"
#include "DistanceHelper.h"
#include "ToDAlgorithm.h"

static const float FE_DENOMINATOR = 255.0f;
static const std::vector<float> FE_MEAN = {0.485, 0.456, 0.406};
static const std::vector<float> FE_STD = {0.229, 0.224, 0.225};
static const int FE_OUTPUT_LENGTH = 128;

class FaceEmbedding : public ToDAlgorithm {
public:
    explicit FaceEmbedding(ToDConf *inConf);
    ~FaceEmbedding() = default;
    ToDResults* EvalLoop(std::string folder, std::string filename) override;

    void TrainLoop(std::string folder, std::string filename) override
    {
        // DO NOTHING
    }

    ToDResults* Calc(std::string folder, std::string filename) override
    {
        // DO NOTHING
        return nullptr;
    }

    std::unique_ptr<MindDataAdapter>
    InitMDAdapter(const std::string &folder, const std::string &filename);

private:
    bool CheckMDErrors(int success, const MDRow& row);
    void DeleteImagesAndResetAdapter(std::vector<std::string> imagesToDelete);
    void HandleFaceEmbedding(int faceId, MDRow* row, std::list<std::unique_ptr<ImageItem>>& frEmbeddingList,
                             float* pEmbeddings, std::vector<float>& faceEmbeddings);
};

#endif  // TOD_ALGORITHMS_FACEEMBEDDING_H
