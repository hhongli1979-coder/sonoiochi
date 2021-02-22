/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_TODALGORITHM_H
#define TOD_ALGORITHMS_TODALGORITHM_H

#include <map>
#include <memory>
#include <string>

#include "Core/Common.h"
#include "Core/Conf.h"
#include "Core/FileHelper.h"
#include "Core/ToDGenericValue.h"
#include "Core/ImageItem.h"
#include "MD/MindDataAdapter.h"

static const int ONE_MILION = 1000000;
static const std::string BIG_IMAGE = "BIG IMAGE";
static const std::string WRONG_IMAGE = "WRONG IMAGE";
struct ToDConf {
    std::map<std::string, std::unique_ptr<ValueBase>> params;
};

struct ToDResults {
    std::map<std::string, std::unique_ptr<ValueBase>> params;
    std::map<std::string, std::list<std::unique_ptr<ImageItem>>>  modelOutput;
    std::string modelOutputKey;
};

class ToDAlgorithm {
public:
    explicit ToDAlgorithm(ToDConf *conf);
    virtual ~ToDAlgorithm()
    {
        if (mConf != nullptr) {
            delete mConf;
        }
    };
    virtual ToDResults* EvalLoop(std::string folder, std::string filename) = 0;
    virtual void TrainLoop(std::string folder, std::string filename) = 0;
    virtual ToDResults* Calc(std::string folder, std::string filename) = 0;
    bool HasInference()
    {
        auto& params = mConf->params;
        if (mConf->params.empty()) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm HasInference- mConf->params is empty, return");
            return false;
        }
        return GENERIC_VAL(params["HasInference"], bool);
    }
    bool HasTrain()
    {
        auto& params = mConf->params;
        if (mConf->params.empty()) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm HasTrain- mConf->params is empty, return");
            return false;
        }
        return GENERIC_VAL(params["HasTrain"], bool);
    }
    bool HasCalc()
    {
        auto& params = mConf->params;
        if (mConf->params.empty()) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "ToDAlgorithm HasCalc- mConf->params is empty, return");
            return false;
        }
        return GENERIC_VAL(params["HasCalc"], bool);
    }
    std::string GetChainDataPath() const
    {
        auto& params = mConf->params;
        if (mConf->params.empty()) {
            __android_log_print(ANDROID_LOG_ERROR, TAG,
                "ToDAlgorithm GetChainDataPath- mConf->params is empty, return");
            return " ";
        }
        return GENERIC_VAL(params["chainDataPath"], std::string);
    }
    static std::unique_ptr<ToDAlgorithm> Factory(std::string& todAlgoName,
                                                        ToDConf *inConf);

protected:
    ToDConf *mConf;
};

#endif  // TOD_ALGORITHMS_TODALGORITHM_H
