cmake_minimum_required(VERSION 3.4.1)

message("********* Project_SOURCE_DIR = ${Project_SOURCE_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${Project_SOURCE_DIR}/libs/${ANDROID_ABI})
set(CMAKE_CXX_STANDARD 17)

set(SECUREC_LIBRARY securec)

add_library( # Sets the name of the library.
        securec
        SHARED
        IMPORTED
        )

set_target_properties(
        securec
        PROPERTIES
        IMPORTED_LOCATION ${Project_SOURCE_DIR}/../../../libs/arm64-v8a/libsecurec.a
)

file(GLOB_RECURSE cpp_src "${Project_SOURCE_DIR}/*.cpp" "${Project_SOURCE_DIR}/*.h")
file(GLOB_RECURSE c_src "${Project_SOURCE_DIR}/*.c")

add_library(mindspore-jni SHARED
        ${cpp_src}
        ${c_src}
#            ./mindspore_mock.cpp
            #ToD/Core/Conf.cpp
            #ToD/Core/ToDAPI.cpp
            #ToD/Core/ImageItem.cpp
            #ToD/Core/CategoryHelper.cpp
            #ToD/Core/MSLiteAdapter.cpp
            #ToD/Core/Statistics.cpp

            #ToD/Algorithms/ToDAlgorithm.cpp
            #ToD/Algorithms/Embeddings.cpp
            #ToD/Algorithms/FewShotLearning.cpp
            #ToD/Algorithms/FewShotPredefinedCategories.cpp
            #ToD/Algorithms/FaceDetection.cpp
            #ToD/Algorithms/FaceEmbedding.cpp
            #ToD/Algorithms/Brisque.c

            #ToD/CV/CVEngine.cpp
            #ToD/Core/FileHelper.cpp

            #ToD/CV/ImageTools.c
        )

include_directories(${Project_SOURCE_DIR}/mindspore-lite/)
include_directories(${Project_SOURCE_DIR}/mindspore-lite/third_party/securec/include)
include_directories(${Project_SOURCE_DIR}/mindspore-lite/third_party)
#include_directories(${CMAKE_SOURCE_DIR}/src/main/cpp)
#include_directories(${CMAKE_SOURCE_DIR}/src/main/cpp/${MINDSPORELITE_VERSION}/third_party/flatbuffers/include)
#include_directories(${CMAKE_SOURCE_DIR}/src/main/cpp/${MINDSPORELITE_VERSION})
include_directories(${Project_SOURCE_DIR}/mindspore-lite/include)
include_directories(${Project_SOURCE_DIR}/mindspore-lite/include/ir/dtype)
#include_directories(${CMAKE_SOURCE_DIR}/src/main/cpp/${MINDSPORELITE_VERSION}/include/schema)


include_directories(${Project_SOURCE_DIR}/minddata)

add_library(mindspore-lite SHARED IMPORTED)
set_target_properties(mindspore-lite PROPERTIES IMPORTED_LOCATION
        ${Project_SOURCE_DIR}/mindspore-lite/lib/libmindspore-lite.so)

add_library(minddata-lite SHARED IMPORTED)
set_target_properties(minddata-lite PROPERTIES IMPORTED_LOCATION
        ${Project_SOURCE_DIR}/minddata/lib/libminddata-lite.so
)

add_library( # Sets the name of the library.
        libsvm
        SHARED
        libsvm/svm.cpp
        )

include_directories(
        ToD
)

# Searches for a specified prebuilt library and stores the path as a
# variable. Because CMake includes system libraries in the search path by
# default, you only need to specify the name of the public NDK library
# you want to add. CMake verifies that the library exists before
# completing its build.

find_library(# Sets the name of the path variable.
        log-lib
        # Specifies the name of the NDK library that
        # you want CMake to locate.
        log)

# Specifies libraries CMake should link to your target library. You
# can link multiple libraries, such as libraries you define in this
# build script, prebuilt third-party libraries, or system libraries.
target_link_libraries(mindspore-jni
        libsvm
        mindspore-lite
        minddata-lite
        securec
#        hiai
        android
        ${log-lib}
        )

add_custom_command()
