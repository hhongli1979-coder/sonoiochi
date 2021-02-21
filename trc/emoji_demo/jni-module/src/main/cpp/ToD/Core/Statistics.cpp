/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "Statistics.h"

void Statistics::UpdateLatency(const std::string& type, long latency, int latencyCount)
{
    if (stats.find(type) == stats.end()) {
        stats.insert(make_pair(type, std::make_pair(latency, latencyCount)));
    } else {
        auto& it = stats.find(type)->second;
        it.first += latency;
        it.second += latencyCount;
    }
}

void Statistics::Print() const
{
    auto it = stats.begin();
    double baseNum = 1000000;
    while (it != stats.end()) {
        std::string type = std::string(it->first) + "(ms)";
        auto pair = it->second;
        auto avg = pair.first / pair.second / baseNum;
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "%s: %lf", type.c_str(), avg);
        it++;
    }
}
