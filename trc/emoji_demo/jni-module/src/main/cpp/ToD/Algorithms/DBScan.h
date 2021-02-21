/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_ALGORITHMS_DBSCAN_H
#define TOD_ALGORITHMS_DBSCAN_H

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "Core/Common.h"
#include "DistanceHelper.h"
#include "FaceEmbedding.h"

const int UNCLASSIFIED = -1;
const int NOISE = -2;
const int SUCCESS = 0;
const int FAILURE = -3;
const float EPSILON = 0.29;

struct Point {
    std::string imgFileName;
    std::vector<float> embedding;
    int clusterID;
    int faceNumber;
    float distance;
    bool isUpdated;
};


class DBScan {
public:
    static DBScan& GetInstance()
    {
        static DBScan instance;
        return instance;
    }

    void AddPoint(std::unique_ptr<Point> point);

    int Run();

    std::vector<int> CalculateCluster(const std::unique_ptr<Point>& point, int& minCluster);

    int ExpandCluster(const std::unique_ptr<Point>& point);

    static inline double CalculateDistance(const std::unique_ptr<Point>& pointCore,
                                           const std::unique_ptr<Point>& pointTarget);

    std::vector<std::unique_ptr<Point>> GetPoints() const;

private:
    DBScan();
    ~DBScan() = default;
    DBScan(const DBScan&) = delete;
    DBScan& operator=(const DBScan&) = delete;
    DBScan operator&(const DBScan&) const = delete;
    std::vector<std::unique_ptr<Point>> points {};
    std::map<std::string, float> filesToDistance {};
    float epsilon = EPSILON;
    static std::string ExtractFilenameFromPath(const std::string& s);
    int clusterID = 0;
    int maxId = 0;
};

#endif  // TOD_ALGORITHMS_DBSCAN_H
