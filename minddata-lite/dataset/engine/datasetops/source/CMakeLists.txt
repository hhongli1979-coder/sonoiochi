file(GLOB_RECURSE _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)
if (NOT ENABLE_ANDROID)
    ms_protobuf_generate(EXAMPLE_SRCS EXAMPLE_HDRS example.proto)
    ms_protobuf_generate(FEATURE_SRCS FEATURE_HDRS feature.proto)
endif()
add_subdirectory(sampler)
add_library(engine-datasetops-source OBJECT
    io_block.cc
    mnist_op.cc
    cifar_op.cc
    random_data_op.cc
    text_file_op.cc
    image_folder_op.cc
    #album_op.cc
    ${EXAMPLE_SRCS}
    ${FEATURE_SRCS}
    )

if (NOT ENABLE_ANDROID)
    add_dependencies(engine-datasetops-source mindspore::protobuf)
    add_library(engine-datasetops-source OBJECT
    # Generator depends on pybind.
    generator_op.cc
    # Mindrecord depends on sqllite.
    mindrecord_op.cc
    # TF reader depends on proto.
    storage_client.cc
    storage_op.cc
    tf_buffer.cc
    tf_client.cc
    tf_reader_op.cc
    # imagefolder and others Decode from libjpeg lib.
    voc_op.cc
    manifest_op.cc
    celeba_op.cc
    )
endif()
