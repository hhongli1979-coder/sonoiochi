/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_EMBEDDINGS_H
#define TOD_ALGORITHMS_EMBEDDINGS_H

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "Core/Common.h"
#include "Core/Conf.h"
#include "Core/MSLiteAdapter.h"
#include "Core/Statistics.h"
#include "Core/ToDGenericValue.h"
#include "DistanceHelper.h"
#include "ToDAlgorithm.h"

static const int RESIZE_WIDTH = 256;
static const int RESIZE_HEIGHT = 256;
static const int CROP_WIDTH = 224;
static const int CROP_HEIGHT = 224;
static const float DENOMINATOR = 255.0f;
static const std::vector<float> MEAN = {0.485, 0.456, 0.406};
static const std::vector<float> STD = {0.229, 0.224, 0.225};
static const int EMBEDDING_OUTPUT_LENGTH = 1000;

class Embeddings : public ToDAlgorithm {
public:
    explicit Embeddings(ToDConf *inConf);
    ~Embeddings() = default;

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

private:
    void InitMDBuffers(MDAlbum& albumConf, std::vector<int>& resizeVec, std::vector<int>& cropVec,
        std::string folder, std::string filename);
    bool CheckMDErrors(int success, MDRow* row);
    static std::vector<float> GetNormalizedImage(const MDRow *row,
        const std::map<std::string, std::unique_ptr<ValueBase>>& params);
};

#endif  // TOD_ALGORITHMS_EMBEDDINGS_H
