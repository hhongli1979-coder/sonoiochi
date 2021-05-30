/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "MSLiteAdapter.h"

mindspore::session::LiteSession* MSLiteAdapter::CreateMsSession(const std::string& net, bool isTrain)
{
    std::string sessionKey = net + (isTrain ? "_T" : "_F");
    if (msLiteSessionsAndModels.find(sessionKey) != msLiteSessionsAndModels.end()) {
        return msLiteSessionsAndModels[sessionKey].session;
    }

    std::unique_ptr<char []> buf = nullptr;
    size_t netSize = 0;
    std::string netPath = Conf::GetInstance().GetInternalStoragePath() + "/" + Conf::GetInstance().GetModelDir() + "/" + net;
    FileHelper::GetInstance().ReadFile(netPath, &netSize, &buf);
    auto model = mindspore::lite::Model::Import(buf.get(), netSize);

    std::unique_ptr<mindspore::lite::Context> msContext = std::make_unique<mindspore::lite::Context>();
    msContext->device_list_[0].device_info_.cpu_device_info_.cpu_bind_mode_ = mindspore::lite::NO_BIND;
    msContext->thread_num_ = Conf::GetInstance().GetMaxThreads();

    mindspore::session::LiteSession* msSession = mindspore::session::LiteSession::CreateSession(msContext.get());

    auto ret = msSession->CompileGraph(model);

    MSLiteData msliteData;
    msliteData.session = msSession;
    msliteData.model = model;
    msLiteSessionsAndModels.insert(std::make_pair(sessionKey, msliteData));

    model->Free();

    return msSession;
}

void MSLiteAdapter::RunMSLiteModel(mindspore::session::LiteSession *session, const float* image) const
{
    auto inputs = session->GetInputs();
    auto inTensor = inputs.at(0);
    auto* data = static_cast<float*>(inTensor->MutableData());
    std::copy(image, image + inTensor->ElementsNum(), data);
    session->RunGraph();
}

std::vector<float *> MSLiteAdapter::GetMSLiteModelOutput(mindspore::session::LiteSession* session,
                                                         std::string modelOutputTensorNames) const
{
    std::vector<float *> output;
    const std::regex comma(",");
    std::vector<std::string> values {
        std::sregex_token_iterator(modelOutputTensorNames.begin(), modelOutputTensorNames.end(), comma, -1),
        std::sregex_token_iterator()
    };

    for (auto& value : values) {
        float* outputItem = static_cast<float*>(session->GetOutputByTensorName(value)->MutableData());
        output.push_back(outputItem);
    }

    return output;
}

bool MSLiteAdapter::Reset()
{
    auto it = msLiteSessionsAndModels.begin();
    while (it != msLiteSessionsAndModels.end()) {
        if (it->second.session != nullptr) {
            delete it->second.session;
        }

        if (it->second.model != nullptr) {
            delete it->second.model;
        }
        it++;
    }

    msLiteSessionsAndModels.clear();

    return true;
}
