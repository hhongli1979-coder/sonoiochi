/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "ToDAlgorithm.h"

#include "Embeddings.h"
#include "FaceDetection.h"
#include "FewShotPredefinedCategories.h"

ToDAlgorithm::ToDAlgorithm(ToDConf *inConf) : mConf(inConf)
{
    if (mConf == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm - mConf is null, return");
        return;
    }
    auto& params = mConf->params;
    if (mConf->params.empty()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm - mConf->params is empty, return");
        return;
    }
    if (params.find("HasInference") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm - HasInference not found, return");
        return;
    }
    if (params.find("HasTrain") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm - HasTrain not found, return");
        return;
    }
    if (params.find("HasCalc") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm - HasCalc not found, return");
        return;
    }
    if (params.find("chainDataPath") == params.end()) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm - chainDataPath not found, return");
        return;
    }
}

std::unique_ptr<ToDAlgorithm> ToDAlgorithm::Factory(std::string& todAlgoName,
                                                    ToDConf *inConf)
{
    std::unique_ptr<ToDAlgorithm> todAlgorithm;
    if (todAlgoName == "Embeddings") {
        todAlgorithm = std::make_unique<Embeddings>(inConf);
    } else if (todAlgoName == "FewShotPredefinedCategories") {
        todAlgorithm = std::make_unique<FewShotPredefinedCategories>(inConf);
    } else if (todAlgoName == "FaceDetection") {
        todAlgorithm = std::make_unique<FaceDetection>(inConf);
    } else if (todAlgoName == "FaceEmbedding") {
        todAlgorithm = std::make_unique<FaceEmbedding>(inConf);
    }

    return todAlgorithm;
}
