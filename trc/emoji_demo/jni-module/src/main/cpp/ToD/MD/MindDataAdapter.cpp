/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2020. All rights reserved.
 */

#include "MindDataAdapter.h"

#include <android/log.h>
#include <dlfcn.h>

#include <string>

const int LANDMARK_LENGTH = 10;
const size_t MDADPETER_MAX_FILE_NAME_LENGH = 256 * MAX_FACES;
const size_t MDADPETER_MAX_FLOAT_VEC_LENGH = LANDMARK_LENGTH * MAX_FACES;
const int MDADAPTER_RGB_IMAGE_NOF_CHANNELS = 3;
const int MDADAPTER_BW_IMAGE_NOF_CHANNELS = 1;

void* MindDataAdapter::pLib = nullptr;
MDToDApi_createPipeLine_t MindDataAdapter::createPipeLine = nullptr;
MDToDApi_GetNext_t MindDataAdapter::getNext = nullptr;
MDToDApi_Stop_t MindDataAdapter::stop = nullptr;
MDToDApi_Destroy_t MindDataAdapter::destroy = nullptr;
MDToDApi_UpdateEmbeding_t MindDataAdapter::updateEmbeding = nullptr;
MDToDApi_UpdateStringArray_t MindDataAdapter::updateStringArray = nullptr;
MDToDApi_UpdateFloatArray_t MindDataAdapter::updateFloatArray = nullptr;
MDToDApi_UpdateIsForTrain_t MindDataAdapter::updateIsForTrain = nullptr;
MDToDApi_UpdateNoOfFaces_t MindDataAdapter::updateNoOfFaces = nullptr;
//MDToDApi_RestartIter_t MindDataAdapter::restartIter = nullptr;

void MindDataAdapter::ConnectLib()
{
    if (pLib != nullptr) {
        return;
    }

    pLib = ::dlopen("libminddata-lite.so", RTLD_LAZY);
    if (pLib == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "fail to load libminddata-lite.so");
    }

    createPipeLine = (MDToDApi_createPipeLine_t)::dlsym(pLib, "MDToDApi_createPipeLine");
    getNext = (MDToDApi_GetNext_t)::dlsym(pLib, "MDToDApi_GetNext");
    stop = (MDToDApi_Stop_t)::dlsym(pLib, "MDToDApi_Stop");
    destroy = (MDToDApi_Destroy_t)::dlsym(pLib, "MDToDApi_Destroy");
    updateEmbeding = (MDToDApi_UpdateEmbeding_t)::dlsym(pLib, "MDToDApi_UpdateEmbeding");
    updateStringArray = (MDToDApi_UpdateStringArray_t)::dlsym(pLib, "MDToDApi_UpdateStringArray");
    updateFloatArray = (MDToDApi_UpdateFloatArray_t)::dlsym(pLib, "MDToDApi_UpdateFloatArray");
    updateIsForTrain = (MDToDApi_UpdateIsForTrain_t)::dlsym(pLib, "MDToDApi_UpdateIsForTrain");
    updateNoOfFaces = (MDToDApi_UpdateNoOfFaces_t)::dlsym(pLib, "MDToDApi_UpdateNoOfFaces");
    //restartIter = MDToDApi_RestartIter;

    if (createPipeLine == nullptr) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "createPipeLine not found");
    }
}
void MindDataAdapter::RemoveLib()
{
    if (pLib == nullptr) {
        return;
    }

    createPipeLine = nullptr;
    getNext = nullptr;
    stop = nullptr;
    destroy = nullptr;
    updateEmbeding = nullptr;
    updateStringArray = nullptr;
    updateFloatArray = nullptr;
    updateIsForTrain = nullptr;
    updateNoOfFaces = nullptr;

    ::dlclose(pLib);

    pLib = nullptr;
}

template<typename T> bool AllocateBuffer(int noOfElemets, T*& pBuffer, size_t& size)
{
    bool retval = false;
    size = 0;
    if (noOfElemets <= 0) {
        return retval;
    }
    auto buf = std::make_unique<T []>(noOfElemets);
    pBuffer = buf.release();
    if (pBuffer != nullptr) {
        size = sizeof(T) * noOfElemets;
        retval = true;
    }
    return retval;
}

template<typename T>
void SetBuff(MDToDBuff_t& buff, T* ptr, size_t size)
{
    // 0, 1, 2, 3 is the index of tensorSize
    buff.TensorSize[0] = 0;
    buff.TensorSize[1] = 0;
    buff.TensorSize[2] = 0;
    buff.TensorSize[3] = 0;
    buff.MaxBuffSize = size;
    buff.DataSize = 0;
    buff.Buff = static_cast<void *>(ptr);
}

bool MindDataAdapter::allocateMemory()
{
    bool memAllocSuccess = true;
    memAllocSuccess &= AllocateBuffer<float>(adpEmbeddingsSize, pMDEmbeddingsBuff, pMDEmbeddingsBuffMaxBytes);
    memAllocSuccess &= AllocateBuffer<float>(adpEmbeddingsSize, pMDFaceEmbeddingsBuff, pMDFaceEmbeddingsBuffMaxBytes);
    memAllocSuccess &= AllocateBuffer<char>(MDADPETER_MAX_FILE_NAME_LENGH, pMDFileNameBuff, pMDFileNameBuffMaxBytes);
    memAllocSuccess &=
            AllocateBuffer<char>(MDADPETER_MAX_FILE_NAME_LENGH, pMDFaceFileNamesBuff, pMDFaceFileNamesBuffMaxBytes);
    memAllocSuccess &= AllocateBuffer<char>(MDADPETER_MAX_FILE_NAME_LENGH, pMDLabelBuff, pMDLabelBuffMaxBytes);
    memAllocSuccess &=
            AllocateBuffer<float>(MDADPETER_MAX_FLOAT_VEC_LENGH, pMDBoundingBoxesBuff, pMDBoundingBoxesBuffMaxBytes);
    memAllocSuccess &=
            AllocateBuffer<float>(MDADPETER_MAX_FLOAT_VEC_LENGH, pMDConfidencesBuff, pMDConfidencesBuffMaxBytes);
    memAllocSuccess &=
            AllocateBuffer<float>(MDADPETER_MAX_FLOAT_VEC_LENGH, pMDLandmarksBuff, pMDLandmarksBuffMaxBytes);
    memAllocSuccess &=
            AllocateBuffer<float>(MDADPETER_MAX_FLOAT_VEC_LENGH, pMDImageQualitiesBuff, pMDImageQualitiesBuffMaxBytes);
    return memAllocSuccess;
}

MindDataAdapter::MindDataAdapter(MDAlbum albumConf)
{
    int meanSize = 3;
    int cropSize = 2;
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "Create MindData adapter createPipeLine");
    MDToDConf MDConf {};
    MDConf.pSchemFile = albumConf.mdaSchemaFile.c_str();
    MDConf.pFolderPath = albumConf.mdaFolderPath.c_str();
    MDConf.pStoragePath = albumConf.mdaStorageFolder.c_str();
    for (int ix = 0; ix < meanSize; ix++) {
        MDConf.MEAN[ix] = 0.0;
        MDConf.STD[ix] = 1.0;
    }
    MDConf.CropSizeWH[0] = MDConf.CropSizeWH[1] = 0;
    MDConf.ResizeSizeWH[0] = MDConf.ResizeSizeWH[1] = 0;
    MDConf.fixOrientation = 0;
    for (int ix = 0; ix < cropSize; ix++) {
        if (albumConf.mdaCropTo.size() == cropSize) {
            MDConf.CropSizeWH[ix] = albumConf.mdaCropTo[ix];
        }
        if (albumConf.mdaResizeTo.size() == cropSize) {
            MDConf.ResizeSizeWH[ix] = albumConf.mdaResizeTo[ix];
            MDConf.fixOrientation = 1;
        }
    }
    adpEmbeddingsSize = albumConf.mdaEmbeddingsSize;
    adpMaxPixelsPerImage = albumConf.mdaMaxPixelsPerImage;
    adpHWCtoCHW = albumConf.mdaHWCtoCHW;
    MDConf.fileid = albumConf.mdaIdToRead;

    for (const auto& str : albumConf.mdaColumnsToRead) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "Create MindData adapter - add column %s",
                            str.c_str());
    }
    char label[MDADPETER_MAX_FILE_NAME_LENGH];
    SetBuff<char>(MDConf.columnsToReadBuff, label, MDADPETER_MAX_FILE_NAME_LENGH);
    // Convert the string vector to a multi string buff
    bool success = MDStringVectorToBuff(albumConf.mdaColumnsToRead, MDConf.columnsToReadBuff);

    adpMDToDApi = nullptr;
    if (!allocateMemory()) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "MindData adapter failed to allocate memory");
    } else if (adpHWCtoCHW || !success) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "MindData adapter not valid configuration");
    } else {
        adpMDToDApi = createPipeLine(MDConf);
    }
    if (adpMDToDApi == nullptr) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "MindData adapter PipeLine create FAILED!!");
    } else {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "MindData adapter PipeLine create SUCCEEDED!!");
    }
}

MindDataAdapter::~MindDataAdapter()
{
    if (adpMDToDApi != nullptr) {
        stop(adpMDToDApi);
    }
    destroy(adpMDToDApi);
    delete[] pMDEmbeddingsBuff;
    pMDEmbeddingsBuffMaxBytes = 0;
    delete[] pMDFaceEmbeddingsBuff;
    pMDFaceEmbeddingsBuffMaxBytes = 0;
    delete[] pMDFileNameBuff;
    pMDFileNameBuffMaxBytes = 0;
    delete[] pMDFaceFileNamesBuff;
    pMDFileNameBuffMaxBytes = 0;
    delete[] pMDLabelBuff;
    pMDFaceFileNamesBuffMaxBytes = 0;
    delete[] pMDBoundingBoxesBuff;
    pMDLabelBuffMaxBytes = 0;
    delete[] pMDConfidencesBuff;
    pMDBoundingBoxesBuffMaxBytes = 0;
    delete[] pMDLandmarksBuff;
    pMDLandmarksBuffMaxBytes = 0;
    delete[] pMDImageQualitiesBuff;
    pMDImageQualitiesBuffMaxBytes = 0;
    adpMDToDApi = nullptr;
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "MindData adapter PipeLineDelete SUCCEEDED!!");
}

void MindDataAdapter::MDToDResultsSetDefaults(MDToDResult_t& MDResults, const MDRow& row)
{
    // Clear MDResults to default values
    MDResults.fileid = -2;
    MDResults.isForTrain = false;
    MDResults.noOfFaces = 0;
    MDResults.orientation = 0;
    // Attache pre allocated memory to results Struct
    SetBuff<float>(MDResults.embeddingBuff, pMDEmbeddingsBuff, pMDEmbeddingsBuffMaxBytes);
    SetBuff<float>(MDResults.faceEmbeddingsBuff, pMDFaceEmbeddingsBuff,
                   pMDFaceEmbeddingsBuffMaxBytes);
    SetBuff<char>(MDResults.fileNameBuff, pMDFileNameBuff, pMDFileNameBuffMaxBytes);
    SetBuff<char>(MDResults.faceFileNamesBuff, pMDFaceFileNamesBuff, pMDFaceFileNamesBuffMaxBytes);
    SetBuff<char>(MDResults.labelBuff, pMDLabelBuff, pMDLabelBuffMaxBytes);
    SetBuff<float>(MDResults.boundingBoxesBuff, pMDBoundingBoxesBuff, pMDBoundingBoxesBuffMaxBytes);
    SetBuff<float>(MDResults.confidencesBuff, pMDConfidencesBuff, pMDConfidencesBuffMaxBytes);
    SetBuff<float>(MDResults.landmarksBuff, pMDLandmarksBuff, pMDLandmarksBuffMaxBytes);
    SetBuff<float>(MDResults.imageQualitiesBuff, pMDImageQualitiesBuff,
                   pMDImageQualitiesBuffMaxBytes);
    SetBuff<uint8_t>(MDResults.imageBuff, row.image.Data(), row.image.Capacity());
}

void MindDataAdapter::updateRow(const MDToDResult_t& MDResults, MDRow& row)
{
    row.fileId = MDResults.fileid;
    row.isForTrain = (MDResults.isForTrain == 1);
    row.noOfFaces = MDResults.noOfFaces;
    row.orientation = MDResults.orientation;
    MDBuffToString(MDResults.fileNameBuff, row.imageFileName);
    MDBuffToStringVector(MDResults.labelBuff, row.labels);
    MDBuffToVector<float>(MDResults.embeddingBuff, row.embeddings);
    MDBuffToStringVector(MDResults.faceFileNamesBuff, row.faceFileNames);
    MDBuffToVector<float>(MDResults.faceEmbeddingsBuff, row.faceEmbeddings);
    MDBuffToVector<float>(MDResults.boundingBoxesBuff, row.boundingBoxes);
    MDBuffToVector<float>(MDResults.confidencesBuff, row.confidences);
    MDBuffToVector<float>(MDResults.landmarksBuff, row.landmarks);
    MDBuffToVector<float>(MDResults.imageQualitiesBuff, row.imageQualities);

    int tensorSize = 4;
    for (int ix = 0; ix < tensorSize; ix++) {
        // Create variable size imageDBHWC vector (same as minddata Tesnor  shape)
        if (MDResults.imageBuff.TensorSize[ix] > 0) {
            row.imageDimsBHWC.push_back(MDResults.imageBuff.TensorSize[ix]);
        }
    }
}

void MindDataAdapter::RestartIter() {
  MDToDApi_RestartIter(adpMDToDApi);
}


int MindDataAdapter::GetNext(MDRow& row)
{
    row.Clear();
    if (row.image.Capacity() < adpMaxPixelsPerImage * MDADAPTER_RGB_IMAGE_NOF_CHANNELS) {
        row.image.Reserve(adpMaxPixelsPerImage * MDADAPTER_RGB_IMAGE_NOF_CHANNELS);
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "Set image vector to max expected image size %d bytes",
                            adpMaxPixelsPerImage * MDADAPTER_RGB_IMAGE_NOF_CHANNELS);
    }

    MDToDResult_t MDResults;
    MDToDResultsSetDefaults(MDResults, row);

    int status = getNext(adpMDToDApi, &MDResults);
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "get next return status %d", status);
    if (status == 0) {
        updateRow(MDResults, row); // read all data to row

        // Check image size and type for errors, update image size.
        int imageNofElements = MDResults.imageBuff.DataSize / sizeof(uint8_t);
        int channelSize = MDResults.imageBuff.TensorSize[1] * MDResults.imageBuff.TensorSize[2];
        int noOfChannels = MDResults.imageBuff.TensorSize[3];
        if (channelSize > adpMaxPixelsPerImage) {
            __android_log_print(ANDROID_LOG_INFO, TAG,
                                "WARNINIG: Image too large !!! expected max image size "
                                "%d, actual image size %d, image discarded ",
                                adpMaxPixelsPerImage, channelSize);
            status = 1;
        } else {
            if (imageNofElements == 0) {
                __android_log_print(ANDROID_LOG_DEBUG, TAG, "DEBUG: no image read");
            } else if (imageNofElements == channelSize * noOfChannels) {
                if (MDADAPTER_BW_IMAGE_NOF_CHANNELS == noOfChannels) {
                    __android_log_print(ANDROID_LOG_INFO, TAG,
                                        "WARNINIG: 1 channel image detected, "
                                        "Unsupported!!! - image discarded ");
                    status = 1;
                } else if (MDADAPTER_RGB_IMAGE_NOF_CHANNELS == noOfChannels) {
                    __android_log_print(ANDROID_LOG_INFO, TAG, "INFO: 3 channel image detected ");
                    row.image.Resize(imageNofElements);
                }
            } else {
                __android_log_print(ANDROID_LOG_INFO, TAG, "WARNINIG: Unexpected image size %zu, image discarded ",
                                    MDResults.imageBuff.DataSize);
                status = 1;
            }
        }
    }
    return status;
}

int MindDataAdapter::UpdateRow(MDRow *row)
{
    int status = 0;
    for (const auto& col : row->updatedColumns) {
        if (col == "label") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            UpdateStringVec(row->labels, col);
        } else if (col == "_faceFileNames") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            UpdateStringVec(row->faceFileNames, col);
        } else if (col == "_embedding") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            updateEmbeding(adpMDToDApi, col.c_str(), row->embeddings.data(), row->embeddings.size());
        } else if (col == "_faceEmbeddings") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            if (!row->faceEmbeddings.empty())
                updateEmbeding(adpMDToDApi, col.c_str(), row->faceEmbeddings.data(), row->faceEmbeddings.size());
        } else if (col == "_isForTrain") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            status = updateIsForTrain(adpMDToDApi, (int32_t)(row->isForTrain ? 1 : 0));
        } else if (col == "_noOfFaces") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            status = updateNoOfFaces(adpMDToDApi, row->noOfFaces);
        } else if (col == "_boundingBoxes") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            status = UpdateFloatVec(row->boundingBoxes, col);
        } else if (col == "_confidences") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            status = UpdateFloatVec(row->confidences, col);
        } else if (col == "_landmarks") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            status = UpdateFloatVec(row->landmarks, col);
        } else if (col == "_imageQualities") {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "save column %s", col.c_str());
            status = UpdateFloatVec(row->imageQualities, col);
        } else {
            __android_log_print(ANDROID_LOG_DEBUG, TAG, "ERROR: can't save column %s", col.c_str());
        }
    }
    row->updatedColumns.clear();
    return status;
}

int MindDataAdapter::UpdateStringVec(const std::vector<std::string>& strVec, const std::string& column) const
{
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "UpdateStringVec String array size %lu column %s", strVec.size(),
                        column.c_str());
    // Creat MDToD Object and buffer on the stack
    MDToDBuff_t labelBuff;
    char label[MDADPETER_MAX_FILE_NAME_LENGH];
    labelBuff.MaxBuffSize = MDADPETER_MAX_FILE_NAME_LENGH;
    labelBuff.Buff = label;
    labelBuff.DataSize = 0;

    std::string longStr;
    for (const auto& str : strVec) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "String: %s sring size %lu", str.c_str(), str.size());
        longStr.append(str);
        longStr.push_back('\0');
    }
    if (longStr.size() > labelBuff.MaxBuffSize) {
        __android_log_print(ANDROID_LOG_DEBUG, TAG, "String array exceed limit (%zu)", labelBuff.MaxBuffSize);
        return -1;
    }
    memcpy_s(labelBuff.Buff, longStr.size(), longStr.data(), longStr.size());
    labelBuff.DataSize = longStr.size();
    int status = updateStringArray(adpMDToDApi, column.c_str(), labelBuff);
    return status;
}

int MindDataAdapter::UpdateFloatVec(std::vector<float> vec, const std::string& column)
{
    __android_log_print(ANDROID_LOG_DEBUG, TAG, "UpdateFloatVec float array size %lu column %s", vec.size(),
                        column.c_str());
    // Creat MDToD Object and buffer on the stack
    MDToDBuff_t floatBuff;
    floatBuff.Buff = vec.data();
    floatBuff.DataSize = vec.size() * sizeof(float);
    floatBuff.MaxBuffSize = floatBuff.DataSize;

    int status = updateFloatArray(adpMDToDApi, column.c_str(), floatBuff);
    return status;
}
