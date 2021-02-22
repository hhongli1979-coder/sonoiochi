/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#ifndef TOD_MD_MINDDATAADAPTER_H
#define TOD_MD_MINDDATAADAPTER_H

#include <fstream>
#include <string>
#include <vector>

#include "Core/Common.h"
#include "MDToDApi.h"
#include "securec/include/securec.h"

const size_t MAX_FACES = 50;
const int  NUM_OF_FACE = 128;
const int MDADPETER_MAX_IMAGE_CHANNEL_SIZE = 4000 * 3000;

class ImageBuff {
public:
    uint8_t* imgBuff;
    ImageBuff() : imgSize(0), imgCapacity(0), imgBuff(nullptr)
    {
    }

    explicit ImageBuff(size_t capacity) : imgSize(0), imgCapacity(0), imgBuff(nullptr)
    {
        imgCapacity = capacity;
    }

    ~ImageBuff()
    {
        if (imgBuff != nullptr) {
            delete[] imgBuff;
            imgBuff = nullptr;
            imgCapacity = 0;
        }
    }

    void Reserve(size_t capacity)
    {
        if (imgBuff != nullptr) {
            delete[] imgBuff;
            imgBuff = nullptr;
            imgCapacity = 0;
        }
        if (capacity <= 0) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "ImageBuff capacity is less or equal to zero, return.");
            return;
        }
        imgBuff = new (std::nothrow) uint8_t[capacity];
        if (imgBuff != nullptr) {
            imgCapacity = capacity;
        }
        imgSize = 0;
    }

    void Resize(int size)
    {
        if (size <= imgCapacity) {
            imgSize = size;
        }
    }

    int Size() const
    {
        return imgSize;
    }
    size_t Capacity() const
    {
        return imgCapacity;
    }
    uint8_t *Data() const
    {
        return imgBuff;
    }
    void Clear()
    {
        imgSize = 0;
    }
    bool Empty() const
    {
        bool retVal = false;
        if (imgSize == 0) {
            retVal = true;
        }
        return retVal;
    }

private:
    int imgSize;
    size_t imgCapacity;
};

// resuts class
class MDRow {
public:
    uint64_t fileId;
    std::string imageFileName;
    std::vector<std::string> labels;
    ImageBuff image;
    std::vector<int> imageDimsBHWC;
    // optional, Prefix typed
    std::vector<float> embeddings;
    bool isForTrain;
    int32_t noOfFaces;
    int32_t orientation;
    std::vector<float> boundingBoxes;
    std::vector<float> confidences;
    std::vector<float> landmarks;
    std::vector<std::string> faceFileNames;
    std::vector<float> imageQualities;
    std::vector<float> faceEmbeddings;
    // updated columns
    std::vector<std::string> updatedColumns;

public:
    MDRow(const MDRow&) = default;
    void operator=(const MDRow&) = delete;
    MDRow()
    {
        Clear();
    }
    ~MDRow()
    {
    }
    void Clear()
    {
        // Mandatory field must have value
        fileId = -1;
        imageFileName = "";
        labels = {""};
        image.Resize(0);
        imageDimsBHWC.clear();
        // Optional fields can be empry
        embeddings.clear();
        isForTrain = false;
        noOfFaces = 0;
        orientation = 0;
        boundingBoxes.clear();
        confidences.clear();
        landmarks.clear();
        faceFileNames.clear();
        imageQualities.clear();
        faceEmbeddings.clear();
        // update commnad parameter
        updatedColumns.clear();
    }
};

// Config class
class MDAlbum {
    std::string mdaFolderPath;
    std::string mdaSchemaFile;
    std::string mdaStorageFolder;
    std::vector<int> mdaResizeTo;
    std::vector<int> mdaCropTo;
    float mdaDENOM;
    std::vector<float> mdaSTD;
    std::vector<float> mdaMEAN;
    std::vector<std::string> mdaColumnsToRead;
    int64_t mdaIdToRead;
    int mdaEmbeddingsSize;
    int mdaMaxPixelsPerImage;
    bool mdaHWCtoCHW;

public:
    MDAlbum()
        : mdaFolderPath(""),
          mdaSchemaFile(""),
          mdaStorageFolder(""),
          mdaDENOM(1.0),
          mdaSTD({1.0, 1.0, 1.0}),
          mdaMEAN({0.0, 0.0, 0.0}),
          mdaHWCtoCHW(false),
          mdaColumnsToRead({"image", "image_filename", "label", "id", "_embedding", "_isForTrain"}),
          mdaIdToRead(-1),
          mdaEmbeddingsSize(MAX_FACES * NUM_OF_FACE),
          mdaMaxPixelsPerImage(MDADPETER_MAX_IMAGE_CHANNEL_SIZE) {
    }
    ~MDAlbum()
    {
    }
    void SetPaths(std::string folderPath, std::string schemaFile, std::string storageFolder)
    {
        mdaFolderPath = folderPath;
        mdaSchemaFile = schemaFile;
        mdaStorageFolder = storageFolder;
    }
    void GetPaths(std::string& folderPath, std::string& schemaFile, std::string& storageFolder)
    {
        folderPath = mdaFolderPath;
        schemaFile = mdaSchemaFile;
        storageFolder = mdaStorageFolder;
    }
    void SetSizes(std::vector<int> resizeTo, std::vector<int> cropTo)
    {
        mdaResizeTo = resizeTo;
        mdaCropTo = cropTo;
    }
    void GetSizes(std::vector<int>& resizeTo, std::vector<int>& cropTo)
    {
        resizeTo = mdaResizeTo;
        cropTo = mdaCropTo;
    }
    void SetStats(float DENOMINATOR, std::vector<float> MEAN, std::vector<float> STD)
    {
        mdaMEAN = MEAN;
        mdaSTD = STD;
        mdaDENOM = DENOMINATOR;
    }
    void GetStats(float& denominator, std::vector<float>& mean, std::vector<float>& std) const
    {
        mean = mdaMEAN;
        std = mdaSTD;
        denominator = mdaDENOM;
    }
    void SetcolumnsToRead(std::vector<std::string> columnsToRead)
    {
        mdaColumnsToRead = columnsToRead;
    }
    void GetcolumnsToRead(std::vector<std::string>& columnsToRead)
    {
        columnsToRead = mdaColumnsToRead;
    }
    void SetIdToRead(int64_t idToRead)
    {
        mdaIdToRead = idToRead;
    }
    void GetIdToRead(int64_t& idToRead)
    {
        idToRead = mdaIdToRead;
    }
    void SetEmbeddingsSize(int embeddingsSize)
    {
        mdaEmbeddingsSize = embeddingsSize;
    }
    void SetEmbeddingsSize(int& embeddingsSize)
    {
        embeddingsSize = mdaEmbeddingsSize;
    }
    void SetMaxImageSize(int maxPixelsPerImage)
    {
        mdaMaxPixelsPerImage = maxPixelsPerImage;
    }
    void GetMaxImageSize(int& maxPixelsPerImage)
    {
        maxPixelsPerImage = mdaMaxPixelsPerImage;
    }

    void SetHWCtoCHW(bool hwCtoChw)
    {
        mdaHWCtoCHW = hwCtoChw;
    }
    void GetHWCtoCHW(bool& hwCtoChw) const
    {
        hwCtoChw = mdaHWCtoCHW;
    }

    bool Validate()
    {
        return true;
    }
    friend class MindDataAdapter;
};
class MindDataAdapter {
    static void* pLib;
    static MDToDApi_createPipeLine_t createPipeLine;
    static MDToDApi_GetNext_t getNext;
    static MDToDApi_Stop_t stop;
    static MDToDApi_Destroy_t destroy;
    static MDToDApi_UpdateEmbeding_t updateEmbeding;
    static MDToDApi_UpdateStringArray_t updateStringArray;
    static MDToDApi_UpdateFloatArray_t updateFloatArray;
    static MDToDApi_UpdateIsForTrain_t updateIsForTrain;
    static MDToDApi_UpdateNoOfFaces_t updateNoOfFaces;

    MDToDApi* adpMDToDApi;
    int adpEmbeddingsSize {};
    int adpMaxPixelsPerImage {};
    float* pMDEmbeddingsBuff {};
    size_t pMDEmbeddingsBuffMaxBytes {};
    float* pMDFaceEmbeddingsBuff {};
    size_t pMDFaceEmbeddingsBuffMaxBytes {};
    char* pMDFileNameBuff {};
    size_t pMDFileNameBuffMaxBytes {};
    char* pMDFaceFileNamesBuff {};
    size_t pMDFaceFileNamesBuffMaxBytes {};
    char* pMDLabelBuff {};
    size_t pMDLabelBuffMaxBytes {};
    float* pMDBoundingBoxesBuff {};
    size_t pMDBoundingBoxesBuffMaxBytes {};
    float* pMDConfidencesBuff {};
    size_t pMDConfidencesBuffMaxBytes {};
    float* pMDLandmarksBuff {};
    size_t pMDLandmarksBuffMaxBytes {};
    float* pMDImageQualitiesBuff {};
    size_t pMDImageQualitiesBuffMaxBytes {};
    bool adpHWCtoCHW {};

public:
    static void ConnectLib();

    static void RemoveLib();

    explicit MindDataAdapter(MDAlbum albumConf);
    bool IsValid()
    {
        if (adpMDToDApi == nullptr) {
            return false;
        }
        return true;
    }

    ~MindDataAdapter();

    int GetNext(MDRow& row);
    void RestartIter();

    int UpdateRow(MDRow *row);

    template<typename T> static int WriteImage(const std::string& imageName, T* image, int h, int w, int c)
    {
        int size = h * w * c;
        try {
            std::ofstream o(imageName, std::ios::binary | std::ios::out);
            if (!o.is_open()) {
                __android_log_print(ANDROID_LOG_DEBUG, TAG, "Error opening image file %s to write", imageName.c_str());
                return 1;
            }
            o.write(reinterpret_cast<const char *>(&h), std::streamsize(sizeof(int)));
            o.write(reinterpret_cast<const char *>(&w), std::streamsize(sizeof(int)));
            o.write(reinterpret_cast<const char *>(&c), std::streamsize(sizeof(int)));
            o.write(reinterpret_cast<const char *>(&size), std::streamsize(sizeof(int)));
            o.write(reinterpret_cast<const char *>(image), std::streamsize(size * sizeof(T)));
            o.close();
        }
        // Catch any exception and convert to Status return code
        catch (const std::exception& err) {
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Error writing image file %s", imageName.c_str());
            return 1;
        }
        return 0;
    }

    template<typename T> static std::vector<T> ReadImage(const std::string& imageName, int& h, int& w, int& c)
    {
        std::vector<T> image;
        h = w = c = 0;
        try {
            std::ifstream fin(imageName, std::ios::binary);
            if (!fin.is_open()) {
                __android_log_print(ANDROID_LOG_ERROR, TAG, "Error opening image file %s to read", imageName.c_str());
                return image;
            }
            int readSize = 0;
            fin.read(reinterpret_cast<char *>(&h), std::streamsize(sizeof(int)));
            fin.read(reinterpret_cast<char *>(&w), std::streamsize(sizeof(int)));
            fin.read(reinterpret_cast<char *>(&c), std::streamsize(sizeof(int)));
            fin.read(reinterpret_cast<char *>(&readSize), std::streamsize(sizeof(int)));
            int imageSize = h * w * c;
            if (readSize != imageSize) {
                h = w = c = 0;
                __android_log_print(ANDROID_LOG_INFO, TAG, "Error reading image file %s not a valide image file",
                                    imageName.c_str());
            } else {
                image.resize(imageSize);
                fin.read(reinterpret_cast<char *>(image.data()), std::streamsize(imageSize * sizeof(T)));
            }

            fin.close();
        } catch (const std::exception& err) {
            image.clear();
            h = w = c = 0;
            __android_log_print(ANDROID_LOG_ERROR, TAG, "Error reading image file %s", imageName.c_str());
            return image;
        }

        return image;
    }

private:
    int UpdateStringVec(const std::vector<std::string>& strVec, const std::string& column) const;
    int UpdateFloatVec(std::vector<float> vec, const std::string& column);
    void MDToDResultsSetDefaults(MDToDResult_t& MDResults, const MDRow& row);
    void updateRow(const MDToDResult_t& MDResults, MDRow& row);
    bool allocateMemory();

    template<typename T> static void MDBuffToVector(MDToDBuff_t mdBuff, std::vector<T>& vec)
    {
        if (vec.size() > 0) {
            vec.clear();
        }
        if (mdBuff.DataSize > 0) {
            int nofElements = mdBuff.DataSize / sizeof(T);
            vec.assign(reinterpret_cast<T *>(mdBuff.Buff), reinterpret_cast<T *>(mdBuff.Buff) + nofElements);
        }
    }

    static void MDBuffToStringVector(MDToDBuff_t mdBuff, std::vector<std::string>& strVec)
    {
        strVec.clear();
        if (mdBuff.DataSize > 0) {
            const char* p = static_cast<char*>(mdBuff.Buff);
            do {
                strVec.push_back(std::string(p));
                p += strVec.back().size() + 1;
            } while (p < reinterpret_cast<char *>(mdBuff.Buff) + mdBuff.DataSize);
        }
    }

    static bool MDStringVectorToBuff(const std::vector<std::string> strVec, MDToDBuff_t& mdBuff)
    {
        std::string longStr;
        for (const auto& str : strVec) {
            longStr.append(str);
            longStr.push_back('\0');
        }
        if (longStr.size() > mdBuff.MaxBuffSize) {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "String array exceed limit (%zu)", mdBuff.MaxBuffSize);
            return false;
        }
        memcpy_s(mdBuff.Buff, longStr.size(), longStr.data(), longStr.size());
        mdBuff.DataSize = longStr.size();
        return true;
    }

    static void MDBuffToString(MDToDBuff_t mdBuff, std::string& str)
    {
        if (mdBuff.DataSize > 0) {
            const char* p = reinterpret_cast<char *>(mdBuff.Buff);
            str = std::string(p);
        }
    }
};

#endif  // TOD_MD_MINDDATAADAPTER_H
