if(NOT WIN32)
        include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/opencv-4.2.0/include/opencv4)
        link_directories(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/opencv-4.2.0/lib)
        file(GLOB NNIE_DATA_PROCESS_SRC
                ${CMAKE_CURRENT_SOURCE_DIR}/*.cc
                )
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D_GLIBCXX_USE_CXX11_ABI=0")
        add_library(mslite_nnie_data_process SHARED ${NNIE_DATA_PROCESS_SRC})

        target_link_libraries(mslite_nnie_data_process
                opencv_core
                opencv_imgproc
                opencv_imgcodecs
                dl
                )
        if(${CMAKE_BUILD_TYPE} STREQUAL "Release")
                add_custom_command(TARGET mslite_nnie_data_process POST_BUILD COMMAND strip
                        ${CMAKE_CURRENT_BINARY_DIR}/libmslite_nnie_data_process.so)
        endif()
endif()
