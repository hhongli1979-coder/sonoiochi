/**
 * Copyright 2024-2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "anal_comm_group_dist.h"
#include "../status.h"
#include <iostream>
#include <fstream>
#include <string>
#include <unordered_map>
#include <set>
#include "json/json.h"

namespace mindspore {
namespace parallel {
    using namespace std;
    // 'int' represent 'superPod Info'
    // 'unordered_map<string, unordered_map<int, DeviceInfo>>' represent 'serverInfo'
    // 'unordered_map<int, DeviceInfo>' represent 'rank_id-DeviceInfo pairs collection'
    unordered_map<int, unordered_map<string, unordered_map<int, DeviceInfo>>> g_rankTable;
    unordered_map<string, int> g_serverSuperpodMap;
    unordered_map<int, string> g_deviceServerMap;
    set<string> g_ServerList;

    unordered_map<string, vector<int>> g_commGrpInfo;
    unordered_map<string, unordered_map<int, unordered_map<string, set<int>>>> g_commGrpDist;

    Status AnalyseRanktable(const string &fileNme) {
        ifstream file(fileName, fstream::binary);
        if (!file.is_open()) {
            MS_LOG(ERROR) << "open file " << fileName << "failed!";
            return FAILED;
        }

        Json::Value root;
        Json::Reader reader;
        if (!reader.parse(file, root, false)) {
            MS_LOG(ERROR) << "parse " << fileName << " failed!";
            file.close();
            return FAILED;
        }

        // storage superPod and server
        const Json::Value superPodList = root["super_pod_list"];
        for (const auto& superPod : superPodList) {
            int superPodId = stoi(superPod["super_pod_id"].asString());
            if (g_rankTable.find(superPodId) != g_rankTable.end()) {
                MS_LOG(ERROR) << "There are duplicate super_pod_ids in super_pod_list, unable to parse!";
                file.close();
                return FAILED;
            }
            g_rankTable[superPodId];
            const Json::Value serverList = superPod["server_list"];
            for (const auto& server : serverList) {
                string serverId = server["server_id"].asString();
                if (g_serverSuperpodMap.find(serverId) != g_serverSuperpodMap.end()) {
                    MS_LOG(ERROR) << "There are duplicate server_ids in super_pod_list, unable to parse!";
                    file.close();
                    return FAILED;
                }
                g_rankTable[superPodId][serverId];
                g_serverSuperpodMap[serverId] = superPodId;
            }
        }

        // storage server and device
        const Json::Value server_list = root["server_list"];
        for (const auto& server : server_list) {
            string serverId = server["server_id"].asString();
            if (g_serverSuperpodMap.find(serverId) == g_serverSuperpodMap.end()) {
                MS_LOG(ERROR) << "serverId " << serverId << " of server_list not in super_pod_list, unable to parse!";
                file.close();
                return FAILED;
            }

            if (g_serverList.find(serverId) != g_serverList.end()) {
                MS_LOG(ERROR) << "There are duplicate server_ids in server_list, unable to parse!";
                file.close();
                return FAILED;
            }
            g_serverList.insert(serverId);

            const Json::Value devices = server["device"];
            for (const auto& device : devices) {
                DeviceInfo deviceInfo;
                // Assign DeviceInfo
                deviceInfo.deviceId = stoi(device["device_id"].asString());
                deviceInfo.superDeviceId = stoi(device["super_device_id"].asString());
                deviceInfo.deviceIp = device["device_ip"].asString();
                deviceInfo.rankId = stoi(device["rank_id"].asString());
                int superPodId = g_serverSuperpodMap[serverId];
                if (g_rankTable[superPodId][serverId].find(deviceInfo.rankId) != g_rankTable[superPodId][serverId].end()) {
                    MS_LOG(ERROR) << "There are duplicate rank_ids in 910c_ranktable.json, unable to parse!";
                    file.close();
                    return FAILED;
                }
                g_rankTable[superPodId][serverId][deviceInfo.rankId] = deviceInfo;
                g_deviceServerMap[deviceInfo.rankId] = serverId;
            }
        }
        return SUCCESS;
    }

    void GenerateCommGroupDist()
    {
        for (const auto &info : g_commGrpInfo) {
            const vector<int> &commGrp = info.second;
            const string &cnode = info.first;
            for (const auto &rankId : commGrp) {
                string server = g_deviceServerMap[rankId];
                // If rankId of a certain operator communication group not in found in "910c_ranktable.json", exit.
                if (server.empty()) {
                    MS_LOG << "RankId of a certain operator communication group not in found in 910c_ranktable.json.";
                    return FAILED;
                }
                int super_pod = g_serverSuperpodMap[server];
                g_commGroupDistp[cnode][super_pod][server].insert(rankId);
            }
        }
    }
} // parallel
} // mindspore