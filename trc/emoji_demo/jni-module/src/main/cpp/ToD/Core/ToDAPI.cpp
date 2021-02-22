/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "ToDAPI.h"

bool g_preemptiveModeFlag;

bool ToDAPI::Init()
{
    MindDataAdapter::ConnectLib();
    return true;
}

bool ToDAPI::CreateChain(const std::string& chainName)
{
    if (chains.find(chainName) == chains.end()) {
        std::list<std::unique_ptr<ToDAlgorithm>> items;
        chains.insert(std::make_pair<>(chainName, std::move(items)));
        return true;
    }

    return false;
}

bool ToDAPI::AddTodAlgorithm(const std::string& chainName, std::unique_ptr<ToDAlgorithm>& todAlgorithm)
{
    if (chains.find(chainName) != chains.end()) {
        auto& chain = chains[chainName];
        chain.push_back(std::move(todAlgorithm));
    }
    return false;
}

std::vector<ToDResults *> ToDAPI::Execute(const std::string& chainName,
    const std::string& folder, const std::string& filename)
{
    std::vector<ToDResults *> results;
    if ((this == nullptr) || (chains.find(chainName) == chains.end())) {
        return results;
    }

    auto& chain = chains[chainName];
    struct timespec c_start1 {};

    TICK(c_start1);
    for (auto& todAlgorithm : chain) {

        __android_log_print(ANDROID_LOG_DEBUG, TAG, "**************** Running %s *****************",
                            typeid(*todAlgorithm).name());
        if (!filename.empty()) {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "****** File: %s ******", filename.c_str());
        }

        struct timespec c_start2 {};
        TICK(c_start2);

        if (g_preemptiveModeFlag) {
            break;
        }

        if (todAlgorithm->HasInference()) {
            results.push_back(todAlgorithm->EvalLoop(folder, filename));
        }

        if (g_preemptiveModeFlag) {
            break;
        }

        if (todAlgorithm->HasTrain()) {
            todAlgorithm->TrainLoop(folder, filename);
        }

        if (g_preemptiveModeFlag) {
            break;
        }

        if (todAlgorithm->HasCalc()) {
            results.push_back(todAlgorithm->Calc(folder, filename));
        }

        Statistics::GetInstance().UpdateLatency(">>> Latency of Block: " + std::string((typeid(*todAlgorithm).name())),
                                                TOCK(c_start2), 1);

        if (g_preemptiveModeFlag) {
            break;
        }
    }

    if (g_preemptiveModeFlag) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "====== TODAPI g_preemptiveModeFlag = false");
        g_preemptiveModeFlag = false;
        return results;
    }

    __android_log_print(ANDROID_LOG_DEBUG, TAG, "**************** CHAIN EXECUTION IS FINISHED *****************");

    Statistics::GetInstance().UpdateLatency(">>> Latency of Total chain (" + chainName + "): ", TOCK(c_start1), 1);

    Statistics::GetInstance().Print();

    Statistics::GetInstance().Reset();

    return results;
}

bool ToDAPI::Reset()
{
    Statistics::GetInstance().Reset();
    MSLiteAdapter::GetInstance().Reset();
    MindDataAdapter::RemoveLib();
    return true;
}

ToDResults* ToDAPI::GetResult(std::map<std::string, std::list<std::unique_ptr<ImageItem>>> modelOutput, std::string key)
{
    auto results = new ToDResults;
    results->modelOutput = std::move(modelOutput);
    results->modelOutputKey = key;
    return results;
}
