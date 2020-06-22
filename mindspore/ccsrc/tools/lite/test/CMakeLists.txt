add_executable(optest
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/convolution_fp16_test.cc
        )

target_link_libraries(optest minnieir)
