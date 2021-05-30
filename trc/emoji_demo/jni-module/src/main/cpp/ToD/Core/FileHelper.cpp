/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "FileHelper.h"

bool FileHelper::IsFileExist(std::string const &filename)
{
    struct stat buffer {};
    return (stat(filename.c_str(), &buffer) == 0);
}

void FileHelper::DeleteFile(std::string const &filename) const
{
    if (IsFileExist(filename)) {
        remove(filename.c_str());
    }
}

int FileHelper::CreateDataFiles(std::string const &chainPath, std::string const &folder, std::string const &filename)
{
    struct stat info {};

    std::string const &datasetDataPath = folder;
    if (stat(datasetDataPath.c_str(), &info) == 0 && !(info.st_mode & S_IFDIR)) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "ERROR: dataset path = %s is NOT exist!", datasetDataPath.c_str());
        return -1;
    }

    int retValue = MkdirIfNotExist(chainPath + "/json");
    if (retValue == -1) {
        return retValue;
    }

    retValue = MkdirIfNotExist(chainPath + "/output");
    if (retValue == -1) {
        return retValue;
    }

    WriteFile(chainPath + "/schema.json", Conf::GetInstance().GetSchemaContent());
    std::string mappingFilesToJsonFileName;
    std::vector<std::string> mappedFilesToJson;
    GetMappedFiles(chainPath, &mappingFilesToJsonFileName, &mappedFilesToJson);

    DIR *dirp = nullptr;
    std::vector<std::string> existFiles;
    GetSortedExistsFiles(datasetDataPath, &dirp, &existFiles);

    int maxFiles = 0;
    std::ofstream mappingOut;
    mappingOut.open(mappingFilesToJsonFileName, std::ios::app);
    for (const auto& file : existFiles) {
        if (std::find(mappedFilesToJson.begin(), mappedFilesToJson.end(), datasetDataPath + "/" + file)
            != mappedFilesToJson.end()) {
            maxFiles++;
            continue;
        }

        if (!filename.empty() && file != filename) {
            continue;
        }

        WritingJsonFile(chainPath, folder, datasetDataPath, mappingOut, file);

        jsonIndex++;
        maxFiles++;
    }
    mappingOut.close();
    closedir(dirp);

    return maxFiles;
}


void FileHelper::GetMappedFiles(const std::string &chainPath, std::string *mappingFilesToJsonFileName,
    std::vector<std::string> *mappingFilesToJson)
{
    *mappingFilesToJsonFileName = chainPath + "/mapping.txt";
    std::vector<std::string> lines = FileHelper::GetInstance().ReadFile(*mappingFilesToJsonFileName);
    jsonIndex = lines.size();
    for (auto line : lines) {
        const std::regex comma(",");
        std::vector<std::string> items {std::sregex_token_iterator(line.begin(), line.end(), comma, -1),
            std::sregex_token_iterator()};
        mappingFilesToJson->push_back(items[0]);
    }
}

void FileHelper::WritingJsonFile(const std::string &chainPath, const std::string &folder,
                                 const std::string &datasetDataPath, std::ofstream &mappingOut,
                                 const std::string &file) const
{
    rapidjson::StringBuffer s;
    rapidjson::Writer<rapidjson::StringBuffer> writer(s);
    writer.StartObject();
    writer.Key("dataset");
    writer.String(datasetDataPath.c_str(), datasetDataPath.length());

    writer.Key("image_filename");
    writer.StartArray();
    std::string imagePath = datasetDataPath + "/" + file;
    writer.String(imagePath.c_str(), imagePath.length());
    writer.EndArray();

    writer.Key("image");
    writer.String(imagePath.c_str(), imagePath.length());

    writer.Key("id");
    writer.Int(jsonIndex);

    writer.Key("label");
    writer.StartArray();
    std::string unlabeld = "unlabeld";
    writer.String(unlabeld.c_str(), unlabeld.length());
    writer.EndArray();

    writer.Key("_noOfFaces");
    writer.Int(-1);

    writer.Key("_isForTrain");
    writer.Int(0);

    writer.Key("_faceFileNames");
    writer.StartArray();
    std::string none = "none";
    writer.String(none.c_str(), none.length());
    writer.EndArray();

    writer.EndObject();

    std::string indexJson = s.GetString();

    std::string indexFileName = chainPath + "/json/" + std::to_string(jsonIndex) + ".json";
    struct stat buffer {};
    if (stat(indexFileName.c_str(), &buffer) != 0) {
        std::ofstream indexOut;
        indexOut.open(indexFileName, std::ios::out);
        indexOut.write(indexJson.c_str(), indexJson.length() * sizeof(char));
        indexOut.close();

        std::string mapping = folder + "/" + file + "," + std::to_string(jsonIndex) + "\n";
        mappingOut.write(mapping.c_str(), mapping.length() * sizeof(char));
    }
}

void FileHelper::GetSortedExistsFiles(const std::string &datasetDataPath, DIR **dirp,
    std::vector<std::string> *files) const
{
    *dirp = opendir(datasetDataPath.c_str());
    struct dirent* dp;
    while ((dp = readdir(*dirp)) != nullptr) {
        std::string file = dp->d_name;
        if (file == "." || file == "..") {
            continue;
        }

        files->push_back(file);
    }
    std::sort(files->begin(), files->end());
}

void FileHelper::WriteFile(const std::string &filename, const std::string &content) const
{
    std::ofstream schemaOut;
    schemaOut.open(filename, std::ios::out);
    schemaOut.write(content.c_str(), content.length() * sizeof(char));
    schemaOut.close();
}

void FileHelper::AddCategory(const std::map<std::string, std::unique_ptr<ValueBase>>& categoryParams) const
{
    std::string delimiter = "#";
    std::ofstream categoryOut;
    categoryOut.open(GENERIC_VAL(categoryParams.at("categoryFilePath"), std::string), std::ios::app);
    categoryOut << GENERIC_VAL(categoryParams.at("sumEmbeddings"), std::string) << delimiter <<
                   GENERIC_VAL(categoryParams.at("numberOfFiles"), std::string) << delimiter <<
                   GENERIC_VAL(categoryParams.at("threshold"), float) << delimiter <<
                   GENERIC_VAL(categoryParams.at("label"), std::string) << "\n";
    categoryOut.close();
}

std::vector<std::string> FileHelper::ReadFile(const std::string& fileName) const
{
    std::vector<std::string> result;
    if (IsFileExist(fileName)) {
        std::ifstream fin(fileName);
        std::string str;
        while (std::getline(fin, str)) {
            result.push_back(str);
        }
        fin.close();
    }
    return result;
}

void FileHelper::ReadFile(const std::string file, size_t *size, std::unique_ptr<char []> *buf) const
{
    std::ifstream ifs(file);
    ifs.seekg(0, std::ios::end);
    *size = ifs.tellg();
    if (*size <= 0) {
        __android_log_print(ANDROID_LOG_ERROR, TAG,
            "Error in ReadFile - File size %s is less or equal to zero, Exiting.", file.c_str());
        return;
    }
    *buf = std::make_unique<char []>(*size);

    ifs.seekg(0, std::ios::beg);
    ifs.read(buf->get(), *size);
    ifs.close();
}

int FileHelper::GetJsonIndex(std::string const &folder, std::string const &filename) const
{
    std::string file = folder + "/mapping.txt";
    std::vector<std::string> items = ReadFile(file);
    const std::regex comma(",");
    for (auto line : items) {
        std::vector<std::string> items {std::sregex_token_iterator(line.begin(), line.end(), comma, -1),
                                       std::sregex_token_iterator()};
        if (items[0] == filename) {
            return std::stoi(items[1]);
        }
    }
    return -1;
}

int FileHelper::MkdirIfNotExist(const std::string &dirName) const {
    struct stat info {};
    mode_t mode = 0777;
    if (stat(dirName.c_str(), &info) != 0) {
        if (mkdir(dirName.c_str(), mode) == -1) {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "ERROR: couldn't create directory %s ",
                                dirName.c_str());
            return -1;
        }
    }
    return 0;
}