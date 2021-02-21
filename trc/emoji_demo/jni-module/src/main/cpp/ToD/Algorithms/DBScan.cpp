/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "DBScan.h"

DBScan::DBScan()
{
    filesToDistance.clear();
}

int DBScan::Run()
{
    for (auto iter = points.begin(); iter != points.end(); ++iter) {
        (*iter)->isUpdated = false;
        if ((*iter)->clusterID == UNCLASSIFIED) {
            if (ExpandCluster(*iter) == SUCCESS) {
                maxId = clusterID;
                clusterID++;
            }
        }
    }

    return clusterID;
}

int DBScan::ExpandCluster(const std::unique_ptr<Point>& point)
{
    clusterID = maxId + 1;
    int minCluster = UNCLASSIFIED;
    std::vector<int> clusterSeeds = CalculateCluster(point, minCluster);
    int index = 0;
    int indexCorePoint = 0;
    bool decrementMaxId = false;
    std::vector<int>::iterator iterSeeds;
    for (iterSeeds = clusterSeeds.begin(); iterSeeds != clusterSeeds.end(); ++iterSeeds) {
        int newId = (minCluster != UNCLASSIFIED) ? minCluster : clusterID;
        if ((points.at(*iterSeeds)->clusterID == maxId) && (newId != maxId)) {
            decrementMaxId = true;
        }
        int previousId = points.at(*iterSeeds)->clusterID;
        points.at(*iterSeeds)->clusterID = (minCluster != UNCLASSIFIED) ? minCluster : clusterID;
        points.at(*iterSeeds)->isUpdated = (previousId != points.at(*iterSeeds)->clusterID);
        bool match = true;
        for (int i = 0; i < FE_OUTPUT_LENGTH; i++) {
            if (points.at(*iterSeeds)->embedding[i] != point->embedding[i]) {
                match = false;
                break;
            }
        }
        if (match) {
            indexCorePoint = index;
        }
        ++index;
    }
    if (decrementMaxId) {
        maxId--;
    }
    clusterSeeds.erase(clusterSeeds.begin() + indexCorePoint);

    for (std::vector<int>::size_type i = 0, n = clusterSeeds.size(); i < n; ++i) {
        std::vector<int> clusterNeighbors = CalculateCluster(points.at(clusterSeeds[i]), minCluster);
        if (clusterNeighbors.size() >= 0) {
            std::vector<int>::iterator iterNeighbors;
            for (iterNeighbors = clusterNeighbors.begin(); iterNeighbors != clusterNeighbors.end(); ++iterNeighbors) {
                if (points.at(*iterNeighbors)->clusterID == UNCLASSIFIED
                    || points.at(*iterNeighbors)->clusterID == NOISE) {
                    if (points.at(*iterNeighbors)->clusterID == UNCLASSIFIED) {
                        clusterSeeds.push_back(*iterNeighbors);
                        n = clusterSeeds.size();
                    }
                    int previousId = points.at(*iterNeighbors)->clusterID;
                    points.at(*iterNeighbors)->clusterID = (minCluster != UNCLASSIFIED) ? minCluster : clusterID;
                    points.at(*iterNeighbors)->isUpdated = (previousId != points.at(*iterNeighbors)->clusterID);
                }
            }
        }
    }

    return (minCluster != UNCLASSIFIED) ? FAILURE : SUCCESS;
}

std::vector<int> DBScan::CalculateCluster(const std::unique_ptr<Point>& point, int& minCluster)
{
    int index = 0;
    std::vector<int> clusterIndex;
    float localMin = 3;

    for (auto iter = points.begin(); iter != points.end(); ++iter) {
        std::string part1 = ExtractFilenameFromPath((*iter)->imgFileName) + "_" + std::to_string((*iter)->faceNumber);
        std::string part2 = ExtractFilenameFromPath(point->imgFileName) + "_" + std::to_string(point->faceNumber);
        double dist = -2;
        bool isCached = false;
        if (part1 != part2) {
            std::string key = part1 + "#" + part2;
            if (filesToDistance.find(key) != filesToDistance.end()) {  // if found
                dist = filesToDistance[key];
                isCached = true;
            } else {
                dist = CalculateDistance(point, *iter);
                filesToDistance.insert(std::make_pair(key, dist));
            }
        } else {
            dist = 0;
            isCached = true;
        }
        if (dist <= epsilon) {
            if (dist > 0) {
                __android_log_print(ANDROID_LOG_DEBUG, TAG, ">>>%s[%d] vs. %s[%d] Dist=%f isCached=%s",
                                    (*iter)->imgFileName.c_str(), (*iter)->faceNumber, point->imgFileName.c_str(),
                                    point->faceNumber, dist, isCached ? "T" : "F");
            }

            if (minCluster == UNCLASSIFIED || (dist > 0 && dist < localMin)) {
                if (point->clusterID != (*iter)->clusterID) {
                    minCluster = (*iter)->clusterID;
                }
                localMin = dist;
            }
            clusterIndex.push_back(index);
        }
        index++;
    }

    return clusterIndex;
}

inline double DBScan::CalculateDistance(const std::unique_ptr<Point>& pointCore,
                                        const std::unique_ptr<Point>& pointTarget)
{
    return pow(fmax(0, 1 - DistanceHelper::CosineSimilarity(pointCore->embedding, pointTarget->embedding)), 2);
}

std::string DBScan::ExtractFilenameFromPath(const std::string& s)
{
    char sep = '/';

    size_t i = s.rfind(sep, s.length());
    if (i != std::string::npos) {
        std::string res = s.substr(i + 1, s.length());
        return res;
    }

    return ("");
}

void DBScan::AddPoint(std::unique_ptr<Point> point)
{
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "DBScan points size = %d file=%s faceNumber=%d", points.size() + 1,
                        point->imgFileName.c_str(), point->faceNumber);

    points.push_back(std::move(point));
}

std::vector<std::unique_ptr<Point>> DBScan::GetPoints() const
{
    std::vector<std::unique_ptr<Point>> results;
    for (auto &item: points) {
        std::unique_ptr<Point> point = std::make_unique<Point>();
        point->faceNumber = item->faceNumber;
        point->imgFileName = item->imgFileName;
        point->isUpdated = item->isUpdated;
        point->clusterID = item->clusterID;
        point->embedding = item->embedding;
        point->distance = item->distance;
        results.push_back(std::move(point));
    }
    return results;
}
