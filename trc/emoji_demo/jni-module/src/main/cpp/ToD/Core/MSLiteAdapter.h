/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_MSLITEADAPTER_H
#define TOD_CORE_MSLITEADAPTER_H

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../mindspore-lite/include/context.h"
#include "../../mindspore-lite/include/errorcode.h"
#include "../../mindspore-lite/include/lite_session.h"
#include "../../mindspore-lite/include/model.h"
#include "FileHelper.h"

struct MSLiteData {
    mindspore::session::LiteSession* session;
    mindspore::lite::Model* model;
};

class MSLiteAdapter {
public:
    static MSLiteAdapter& GetInstance()
    {
        static MSLiteAdapter instance;
        return instance;
    }

    mindspore::session::LiteSession* CreateMsSession(const std::string& net, bool isTrain);
    void RunMSLiteModel(mindspore::session::LiteSession* session, const float* image) const;
    std::vector<float *> GetMSLiteModelOutput(mindspore::session::LiteSession* session,
                                                     std::string modelOutputTensorNames) const;

    bool Reset();

private:
    std::map<std::string, MSLiteData> msLiteSessionsAndModels;
    MSLiteAdapter() = default;
    ~MSLiteAdapter() = default;
    MSLiteAdapter(const MSLiteAdapter&) = delete;

    MSLiteAdapter& operator=(const MSLiteAdapter&) = delete;
    MSLiteAdapter operator&(const MSLiteAdapter&) const = delete;
};

#endif  // TOD_CORE_MSLITEADAPTER_H
