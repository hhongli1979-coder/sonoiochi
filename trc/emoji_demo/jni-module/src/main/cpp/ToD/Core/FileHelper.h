/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_CORE_FILEHELPER_H
#define TOD_CORE_FILEHELPER_H

#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "../../include/rapidjson/stringbuffer.h"
#include "../../include/rapidjson/writer.h"
#include "Core/Common.h"
#include "Core/Conf.h"
#include "ToDGenericValue.h"

class FileHelper {
public:
    static FileHelper& GetInstance()
    {
        static FileHelper instance;
        return instance;
    }

    static bool IsFileExist(std::string const &filename);
    void DeleteFile(std::string const &filename) const;
    int CreateDataFiles(std::string const &chainPath, std::string const &folder, std::string const &filename);

    void AddCategory(const std::map<std::string, std::unique_ptr<ValueBase>>& categoryParams) const;
    std::vector<std::string> ReadFile(const std::string& fileName) const;
    void ReadFile(const std::string file, size_t *size, std::unique_ptr<char []> *buf) const;
    int GetJsonIndex(std::string const &folder, std::string const &filename) const;

private:
    FileHelper() = default;
    ~FileHelper() = default;
    FileHelper(const FileHelper&) = delete;
    FileHelper& operator=(const FileHelper&) = delete;
    FileHelper operator&(const FileHelper&) const = delete;

    int jsonIndex;

    void WriteFile(const std::string &filename, const std::string &content) const;

    void GetSortedExistsFiles(const std::string &datasetDataPath, DIR **dirp,
                              std::vector<std::string> *files) const;

    void WritingJsonFile(const std::string &chainPath, const std::string &folder,
                         const std::string &datasetDataPath, std::ofstream &mappingOut,
                         const std::string &file) const;

    void GetMappedFiles(const std::string &chainPath, std::string *mappingFilesToJsonFileName,
                        std::vector<std::string> *mappingFilesToJson);

    int MkdirIfNotExist(const std::string &dirName) const;
};

#endif  // TOD_CORE_FILEHELPER_H
