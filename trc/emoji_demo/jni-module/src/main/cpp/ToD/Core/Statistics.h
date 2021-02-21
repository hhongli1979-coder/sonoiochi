/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_STATISTICS_H
#define TOD_CORE_STATISTICS_H

#include <map>
#include <string>
#include <utility>

#include "Common.h"

class Statistics {
public:
    static Statistics& GetInstance()
    {
        static Statistics instance;
        return instance;
    }
    void UpdateLatency(const std::string&, long latency, int latencyCount);
    void Reset()
    {
        stats.clear();
    }
    void Print() const;

private:
    std::map<std::string, std::pair<long, int>> stats;
};

#endif  // TOD_CORE_STATISTICS_H
