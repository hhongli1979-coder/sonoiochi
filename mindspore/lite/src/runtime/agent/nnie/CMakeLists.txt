include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../third_party/hi3516_sdk/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} COMMON_SRC3)

set(LINK_LOCAT_LIB nnie mpi VoiceEngine upvqe dnvqe)

add_library(nnie_rt OBJECT
        ${COMMON_SRC3})
target_link_libraries(nnie_rt ${LINK_LOCAT_LIB} securec)
