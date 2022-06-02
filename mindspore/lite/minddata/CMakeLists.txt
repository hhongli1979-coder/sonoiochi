find_package(Patch)
if(NOT Patch_FOUND)
  message(FATAL_ERROR "Patch not found, please set environment variable MS_PATCH_PATH to path where Patch is located, "
  "usually found in GIT_PATH/usr/bin on Windows")
endif()

include(${TOP_DIR}/cmake/external_libs/jpeg_turbo.cmake)

set(MINDDATA_DIR ${CCSRC_DIR}/minddata/dataset)
set(DATASET_DIR ${CCSRC_DIR}/minddata/dataset)
set(MINDRECORD_DIR ${CCSRC_DIR}/minddata/mindrecord)
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CXX_FLAGS_DEBUG "$ENV{CXXFLAGS} -O0 -g2 -ggdb -fno-inline-functions -fno-omit-frame-pointer \
  -D_LIBCPP_INLINE_VISIBILITY='' -D_LIBCPP_DISABLE_EXTERN_TEMPLATE=1 -DHALF_ENABLE_CPP11_USER_LITERALS=0 \
  -D_FORTIFY_SOURCE=2 -Wno-cpp")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -Werror -Wno-return-std-move -Wno-unused-private-field \
  -Wno-unused-lambda-capture -Wno-sign-compare -Wno-overloaded-virtual -Wno-unneeded-internal-declaration \
  -Wno-unused-variable -Wno-pessimizing-move -Wno-inconsistent-missing-override")

set(CMAKE_CXX_FLAGS "$ENV{CXXFLAGS} -I/usr/local/include -std=c++17 -Wall -fPIC")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OPTION_CXX_FLAGS}")

if(PLATFORM_ARM)
  set(CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -O2 -Werror -Wno-return-std-move -Wno-unused-private-field \
    -Wno-unused-lambda-capture -Wno-sign-compare -Wno-overloaded-virtual -Wno-unneeded-internal-declaration \
    -Wno-unused-variable -Wno-pessimizing-move -Wno-inconsistent-missing-override \
    -DHALF_ENABLE_CPP11_USER_LITERALS=0 -D_FORTIFY_SOURCE=2")
else()
  set(CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -O2 -Wl,--allow-shlib-undefined -DHALF_ENABLE_CPP11_USER_LITERALS=0 \
    -D_FORTIFY_SOURCE=2")
endif()

set(CMAKE_C_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong -Wno-attributes \
  -Wno-deprecated-declarations -Wno-missing-braces ${CMAKE_C_FLAGS}")
set(CMAKE_CXX_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong -Wno-attributes \
  -Wno-deprecated-declarations -Wno-missing-braces -Wno-overloaded-virtual ${CMAKE_CXX_FLAGS}")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-non-virtual-dtor")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sign-compare")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-private-field")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-reorder")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-switch")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-sequence-point")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-variable")
if(PLATFORM_ARM)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-delete-non-virtual-dtor")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-uninitialized")
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-delete-non-abstract-non-virtual-dtor")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-maybe-uninitialized")
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-format")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-attributes")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fvisibility=default")

set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "${CMAKE_SHARED_LINKER_FLAGS} -s")

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/api MINDDATA_API_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/audio MINDDATA_AUDIO_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/callback MINDDATA_CALLBACK_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/core MINDDATA_CORE_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine MINDDATA_ENGINE_SRC_FILES)

# TODO: add cache
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/cache MINDDATA_ENGINE_CACHE_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/consumers MINDDATA_ENGINE_CONSUMERS_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops MINDDATA_ENGINE_DATASETOPS_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops/map_op MINDDATA_ENGINE_DATASETOPS_MAPOP_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops/source MINDDATA_ENGINE_DATASETOPS_SOURCE_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops/source/sampler
  MINDDATA_ENGINE_DATASETOPS_SOURCE_SAMPLER_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/ir/cache MINDDATA_ENGINE_IR_CACHE_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/ir/datasetops MINDDATA_ENGINE_IR_DATASETOPS_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/ir/datasetops/source MINDDATA_ENGINE_IR_DATASETOPS_SOURCE_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt MINDDATA_ENGINE_OPT_SRC_FILES)

# AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt/optional MINDDATA_ENGINE_OPT_OPTIONAL_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt/post MINDDATA_ENGINE_OPT_POST_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt/pre MINDDATA_ENGINE_OPT_PRE_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt/util MINDDATA_ENGINE_OPT_UTIL_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/perf MINDDATA_ENGINE_PERF_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels MINDDATA_KERNELS_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/image MINDDATA_KERNELS_IMAGE_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/data MINDDATA_KERNELS_DATA_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/ir MINDDATA_KERNELS_IR_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/image/lite_cv MINDDATA_KERNELS_IMAGE_LITE_CV_FILES)

# TODO: add text src
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/text MINDDATA_TEXT_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/text/kernels MINDDATA_TEXT_KERNELS_SRC_FILES)
AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/util MINDDATA_UTIL_SRC_FILES)

# mindreocrd src files
AUX_SOURCE_DIRECTORY(${MINDRECORD_DIR}/common MINDRECORD_COMMON_SRC_FILES)

# MSLITE_MINDDATA_IMPLEMENT
# full:    libminddata.so      - opencv(decode, resize, crop, normalize, hwc2chw, ...) backend
# lite_cv: libminddata-lite.so - ccsrc/minddata/dataset/kernels/image/lite_cv backend

if(MSLITE_MINDDATA_IMPLEMENT STREQUAL "full")  # compile libminddata.so
    message(STATUS "Compile minddata in [${MSLITE_MINDDATA_IMPLEMENT}] mode, ENABLE_ANDROID: ${ENABLE_ANDROID}")
    set(MSLITE_REGISTRY_DEVICE "off")

    include(${TOP_DIR}/cmake/external_libs/icu4c.cmake)
    # include(${TOP_DIR}/cmake/external_libs/opencv.cmake)
    include(${TOP_DIR}/cmake/external_libs/sqlite.cmake)
    include(${TOP_DIR}/cmake/external_libs/tinyxml2.cmake)
    include(${TOP_DIR}/cmake/external_libs/cppjieba.cmake)
    include(${TOP_DIR}/cmake/external_libs/sentencepiece.cmake)

    ms_protobuf_generate(EXAMPLE_SRCS EXAMPLE_HDRS ${MINDDATA_DIR}/core/example.proto)
    ms_protobuf_generate(FEATURE_SRCS FEATURE_HDRS ${MINDDATA_DIR}/core/feature.proto)
    ms_protobuf_generate(CACHE_GRPC_SRCS CACHE_GRPC_HDRS ${MINDDATA_DIR}/engine/cache/cache_grpc.proto)
    file(GLOB MD_FBS_FILES ${MINDDATA_DIR}/engine/cache/*.fbs)
    ms_build_flatbuffers_lite(MD_FBS_FILES ${MINDDATA_DIR}/engine/cache/ generated_engine_files ${MINDDATA_DIR}/engine/cache "")

    include_directories("${MINDDATA_DIR}")
    include_directories("${MINDDATA_DIR}/kernels/image")
    include_directories("${TOP_DIR}")

    set(MINDDATA_FULL_SRC
        ${TOP_DIR}/mindspore/lite/src/runtime/cxx_api/types.cc
        ${TOP_DIR}/mindspore/lite/src/runtime/cxx_api/tensor_utils.cc
        ${TOP_DIR}/mindspore/lite/src/runtime/cxx_api/tensor/tensor_impl.cc
        ${TOP_DIR}/mindspore/lite/src/tensor.cc
        ${TOP_DIR}/mindspore/lite/src/common/utils.cc
        ${TOP_DIR}/mindspore/lite/src/runtime/ms_tensor.cc
        ${TOP_DIR}/mindspore/lite/src/common/string_util.cc
        ${TOP_DIR}/mindspore/lite/src/common/lite_utils.cc
        ${CORE_DIR}/utils/status.cc
        # api
        ${DATASET_DIR}/api/audio.cc
        ${DATASET_DIR}/api/config.cc
        ${DATASET_DIR}/api/data_helper.cc
        ${DATASET_DIR}/api/datasets.cc
        ${DATASET_DIR}/api/execute.cc
        ${DATASET_DIR}/api/iterator.cc
        ${DATASET_DIR}/api/samplers.cc
        ${DATASET_DIR}/api/text.cc
        ${DATASET_DIR}/api/transforms.cc
        ${DATASET_DIR}/api/vision.cc
        # common
        ${TOP_DIR}/mindspore/core/utils/system/file_system.cc
        ${TOP_DIR}/mindspore/core/utils/file_utils.cc
        # audio/ir
        ${DATASET_DIR}/audio/ir/kernels/allpass_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/amplitude_to_db_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/angle_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/band_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/bandpass_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/bandreject_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/bass_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/CMakeLists.txt
        ${DATASET_DIR}/audio/ir/kernels/complex_norm_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/compute_deltas_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/contrast_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/db_to_amplitude_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/dc_shift_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/deemph_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/detect_pitch_frequency_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/dither_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/equalizer_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/fade_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/flanger_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/frequency_masking_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/gain_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/griffin_lim_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/highpass_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/inverse_mel_scale_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/lfilter_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/lowpass_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/magphase_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/mask_along_axis_iid_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/mask_along_axis_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/mel_scale_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/mu_law_decoding_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/mu_law_encoding_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/overdrive_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/phaser_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/phase_vocoder_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/riaa_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/sliding_window_cmn_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/spectral_centroid_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/spectrogram_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/time_masking_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/time_stretch_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/treble_biquad_ir.cc
        ${DATASET_DIR}/audio/ir/kernels/vol_ir.cc
        ${DATASET_DIR}/audio/ir/validators.cc
        # audio/kernels
        ${DATASET_DIR}/audio/kernels/allpass_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/amplitude_to_db_op.cc
        ${DATASET_DIR}/audio/kernels/angle_op.cc
        ${DATASET_DIR}/audio/kernels/audio_utils.cc
        ${DATASET_DIR}/audio/kernels/band_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/bandpass_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/bandreject_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/bass_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/biquad_op.cc
        ${DATASET_DIR}/audio/kernels/CMakeLists.txt
        ${DATASET_DIR}/audio/kernels/complex_norm_op.cc
        ${DATASET_DIR}/audio/kernels/compute_deltas_op.cc
        ${DATASET_DIR}/audio/kernels/contrast_op.cc
        ${DATASET_DIR}/audio/kernels/db_to_amplitude_op.cc
        ${DATASET_DIR}/audio/kernels/dc_shift_op.cc
        ${DATASET_DIR}/audio/kernels/deemph_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/detect_pitch_frequency_op.cc
        ${DATASET_DIR}/audio/kernels/dither_op.cc
        ${DATASET_DIR}/audio/kernels/equalizer_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/fade_op.cc
        ${DATASET_DIR}/audio/kernels/flanger_op.cc
        ${DATASET_DIR}/audio/kernels/frequency_masking_op.cc
        ${DATASET_DIR}/audio/kernels/gain_op.cc
        ${DATASET_DIR}/audio/kernels/griffin_lim_op.cc
        ${DATASET_DIR}/audio/kernels/highpass_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/inverse_mel_scale_op.cc
        ${DATASET_DIR}/audio/kernels/lfilter_op.cc
        ${DATASET_DIR}/audio/kernels/lowpass_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/magphase_op.cc
        ${DATASET_DIR}/audio/kernels/mask_along_axis_iid_op.cc
        ${DATASET_DIR}/audio/kernels/mask_along_axis_op.cc
        ${DATASET_DIR}/audio/kernels/mel_scale_op.cc
        ${DATASET_DIR}/audio/kernels/mu_law_decoding_op.cc
        ${DATASET_DIR}/audio/kernels/mu_law_encoding_op.cc
        ${DATASET_DIR}/audio/kernels/overdrive_op.cc
        ${DATASET_DIR}/audio/kernels/phaser_op.cc
        ${DATASET_DIR}/audio/kernels/phase_vocoder_op.cc
        ${DATASET_DIR}/audio/kernels/riaa_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/sliding_window_cmn_op.cc
        ${DATASET_DIR}/audio/kernels/spectral_centroid_op.cc
        ${DATASET_DIR}/audio/kernels/spectrogram_op.cc
        ${DATASET_DIR}/audio/kernels/time_masking_op.cc
        ${DATASET_DIR}/audio/kernels/time_stretch_op.cc
        ${DATASET_DIR}/audio/kernels/treble_biquad_op.cc
        ${DATASET_DIR}/audio/kernels/vol_op.cc
        # callback
        ${DATASET_DIR}/callback/callback_manager.cc
        # core
        ${DATASET_DIR}/core/client.cc
        ${DATASET_DIR}/core/config_manager.cc
        ${DATASET_DIR}/core/cv_tensor.cc
        ${DATASET_DIR}/core/data_type.cc
        ${DATASET_DIR}/core/de_tensor.cc
        ${DATASET_DIR}/core/device_resource.cc
        ${DATASET_DIR}/core/device_tensor.cc
        ${DATASET_DIR}/core/global_context.cc
        ${DATASET_DIR}/core/tensor.cc
        ${DATASET_DIR}/core/tensor_helpers.cc
        ${DATASET_DIR}/core/tensor_row.cc
        ${DATASET_DIR}/core/tensor_shape.cc
        # engine
        ${DATASET_DIR}/engine/perf/monitor.cc
        # disable with pybind & syscall & chmod - ${DATASET_DIR}/engine/perf/cpu_sampler.cc
        ${DATASET_DIR}/engine/perf/connector_size.cc
        # disable ${DATASET_DIR}/engine/perf/auto_tune.cc
        # disable ${DATASET_DIR}/engine/perf/device_queue_tracing.cc
        ${DATASET_DIR}/engine/perf/dataset_iterator_tracing.cc
        ${DATASET_DIR}/engine/perf/profiling.cc
        # disable ${DATASET_DIR}/engine/gnn/graph_data_client.cc
        # disable ${DATASET_DIR}/engine/gnn/tensor_proto.cc
        # disable ${DATASET_DIR}/engine/gnn/grpc_async_server.cc
        # disable ${DATASET_DIR}/engine/gnn/feature.cc
        # disable ${DATASET_DIR}/engine/gnn/graph_shared_memory.cc
        # disable ${DATASET_DIR}/engine/gnn/graph_loader.cc
        # disable ${DATASET_DIR}/engine/gnn/graph_data_impl.cc
        # disable ${DATASET_DIR}/engine/gnn/local_node.cc
        # disable ${DATASET_DIR}/engine/gnn/local_edge.cc
        # disable ${DATASET_DIR}/engine/gnn/graph_data_server.cc
        # disable ${DATASET_DIR}/engine/gnn/graph_feature_parser.cc
        # disable ${DATASET_DIR}/engine/gnn/graph_data_service_impl.cc
        # disable ${DATASET_DIR}/engine/tdt/tdt_handle.cc
        # disable ${DATASET_DIR}/engine/tdt/tdt_plugin.cc
        ${DATASET_DIR}/engine/execution_tree.cc
        # disable ${DATASET_DIR}/engine/serdes.cc
        # disable ${DATASET_DIR}/engine/consumers/python_tree_consumer.cc
        ${DATASET_DIR}/engine/consumers/pull_based_tree_consumer.cc
        ${DATASET_DIR}/engine/consumers/tree_consumer.cc
        ${DATASET_DIR}/engine/data_schema.cc
        ${DATASET_DIR}/engine/opt/pass.cc
        ${DATASET_DIR}/engine/opt/pre/input_validation_pass.cc
        ${DATASET_DIR}/engine/opt/pre/skip_pushdown_pass.cc
        # disable ${DATASET_DIR}/engine/opt/pre/cache_transform_pass.cc
        ${DATASET_DIR}/engine/opt/pre/node_removal_pass.cc
        ${DATASET_DIR}/engine/opt/pre/add_skip_pass.cc
        # disable ${DATASET_DIR}/engine/opt/pre/node_offload_pass.cc
        ${DATASET_DIR}/engine/opt/pre/getter_pass.cc
        ${DATASET_DIR}/engine/opt/pre/deep_copy_pass.cc
        ${DATASET_DIR}/engine/opt/pre/cache_validation_pass.cc
        ${DATASET_DIR}/engine/opt/pre/epoch_ctrl_pass.cc
        #disable ${DATASET_DIR}/engine/opt/post/auto_worker_pass.cc
        ${DATASET_DIR}/engine/opt/post/repeat_pass.cc
        # disable ${DATASET_DIR}/engine/opt/post/generator_node_pass.cc
        ${DATASET_DIR}/engine/opt/optional/tensor_op_fusion_pass.cc
        ${DATASET_DIR}/engine/tree_adapter.cc
        ${DATASET_DIR}/engine/tree_modifier.cc
        # disable ${DATASET_DIR}/engine/cache/cache_request.cc
        # disable ${DATASET_DIR}/engine/cache/storage_manager.cc
        # disable ${DATASET_DIR}/engine/cache/perf/cache_perf.cc
        # disable ${DATASET_DIR}/engine/cache/perf/cache_pipeline_run.cc
        # disable ${DATASET_DIR}/engine/cache/perf/cache_pipeline.cc
        # disable ${DATASET_DIR}/engine/cache/perf/cache_perf_run.cc
        # disable ${DATASET_DIR}/engine/cache/perf/cache_msg.cc
        # disable ${DATASET_DIR}/engine/cache/cache_fbb.cc
        # disable ${DATASET_DIR}/engine/cache/cache_admin_arg.cc
        # disable ${DATASET_DIR}/engine/cache/storage_container.cc
        # disable ${DATASET_DIR}/engine/cache/cache_numa.cc
        # disable ${DATASET_DIR}/engine/cache/cache_grpc_server.cc
        # disable ${DATASET_DIR}/engine/cache/cache_main.cc
        # disable ${DATASET_DIR}/engine/cache/cache_server.cc
        # disable ${DATASET_DIR}/engine/cache/cache_hw.cc
        # disable ${DATASET_DIR}/engine/cache/cache_admin.cc
        # disable ${DATASET_DIR}/engine/cache/cache_service.cc
        # disable ${DATASET_DIR}/engine/cache/cache_ipc.cc
        # disable ${DATASET_DIR}/engine/cache/cache_arena.cc
        # disable ${DATASET_DIR}/engine/cache/cache_grpc_client.cc
        # disable ${DATASET_DIR}/engine/cache/cache_pool.cc
        # disable ${DATASET_DIR}/engine/cache/cache_client.cc
        ${DATASET_DIR}/engine/datasetops/concat_op.cc
        ${DATASET_DIR}/engine/datasetops/source/tedlium_op.cc
        ${DATASET_DIR}/engine/datasetops/source/lj_speech_op.cc
        ${DATASET_DIR}/engine/datasetops/source/gtzan_op.cc
        ${DATASET_DIR}/engine/datasetops/source/sogou_news_op.cc
        ${DATASET_DIR}/engine/datasetops/source/amazon_review_op.cc
        ${DATASET_DIR}/engine/datasetops/source/semeion_op.cc
        ${DATASET_DIR}/engine/datasetops/source/nonmappable_leaf_op.cc
        ${DATASET_DIR}/engine/datasetops/source/mindrecord_op.cc
        ${DATASET_DIR}/engine/datasetops/source/yelp_review_op.cc
        ${DATASET_DIR}/engine/datasetops/source/coco_op.cc
        ${DATASET_DIR}/engine/datasetops/source/yes_no_op.cc
        ${DATASET_DIR}/engine/datasetops/source/udpos_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/source/sampler/python_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/mind_record_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/distributed_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/pk_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/subset_random_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/skip_first_epoch_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/sequential_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/weighted_random_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/subset_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/sampler/random_sampler.cc
        ${DATASET_DIR}/engine/datasetops/source/qmnist_op.cc
        ${DATASET_DIR}/engine/datasetops/source/stl10_op.cc
        ${DATASET_DIR}/engine/datasetops/source/flickr_op.cc
        ${DATASET_DIR}/engine/datasetops/source/csv_op.cc
        ${DATASET_DIR}/engine/datasetops/source/dbpedia_op.cc
        ${DATASET_DIR}/engine/datasetops/source/photo_tour_op.cc
        ${DATASET_DIR}/engine/datasetops/source/caltech_op.cc
        ${DATASET_DIR}/engine/datasetops/source/penn_treebank_op.cc
        ${DATASET_DIR}/engine/datasetops/source/mnist_op.cc
        ${DATASET_DIR}/engine/datasetops/source/iwslt_op.cc
        ${DATASET_DIR}/engine/datasetops/source/emnist_op.cc
        ${DATASET_DIR}/engine/datasetops/source/speech_commands_op.cc
        ${DATASET_DIR}/engine/datasetops/source/yahoo_answers_op.cc
        ${DATASET_DIR}/engine/datasetops/source/text_file_op.cc
        ${DATASET_DIR}/engine/datasetops/source/kmnist_op.cc
        ${DATASET_DIR}/engine/datasetops/source/voc_op.cc
        ${DATASET_DIR}/engine/datasetops/source/places365_op.cc
        ${DATASET_DIR}/engine/datasetops/source/manifest_op.cc
        ${DATASET_DIR}/engine/datasetops/source/album_op.cc
        ${DATASET_DIR}/engine/datasetops/source/wider_face_op.cc
        ${DATASET_DIR}/engine/datasetops/source/libri_tts_op.cc
        ${DATASET_DIR}/engine/datasetops/source/io_block.cc
        ${DATASET_DIR}/engine/datasetops/source/kitti_op.cc
        ${DATASET_DIR}/engine/datasetops/source/cifar_op.cc
        ${DATASET_DIR}/engine/datasetops/source/fake_image_op.cc
        ${DATASET_DIR}/engine/datasetops/source/omniglot_op.cc
        ${DATASET_DIR}/engine/datasetops/source/mappable_leaf_op.cc
        ${DATASET_DIR}/engine/datasetops/source/imdb_op.cc
        ${DATASET_DIR}/engine/datasetops/source/fashion_mnist_op.cc
        ${DATASET_DIR}/engine/datasetops/source/en_wik9_op.cc
        ${DATASET_DIR}/engine/datasetops/source/celeba_op.cc
        ${DATASET_DIR}/engine/datasetops/source/sbu_op.cc
        # TODO ${DATASET_DIR}/engine/datasetops/source/tf_reader_op.cc
        ${DATASET_DIR}/engine/datasetops/source/lsun_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/source/generator_op.cc
        ${DATASET_DIR}/engine/datasetops/source/clue_op.cc
        ${DATASET_DIR}/engine/datasetops/source/random_data_op.cc
        ${DATASET_DIR}/engine/datasetops/source/cityscapes_op.cc
        ${DATASET_DIR}/engine/datasetops/source/div2k_op.cc
        ${DATASET_DIR}/engine/datasetops/source/ag_news_op.cc
        ${DATASET_DIR}/engine/datasetops/source/usps_op.cc
        ${DATASET_DIR}/engine/datasetops/source/wiki_text_op.cc
        ${DATASET_DIR}/engine/datasetops/source/cmu_arctic_op.cc
        ${DATASET_DIR}/engine/datasetops/source/squad_op.cc
        ${DATASET_DIR}/engine/datasetops/source/multi30k_op.cc
        ${DATASET_DIR}/engine/datasetops/source/conll2000_op.cc
        ${DATASET_DIR}/engine/datasetops/source/lfw_op.cc
        ${DATASET_DIR}/engine/datasetops/source/image_folder_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/cache_base_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/cache_op.cc
        ${DATASET_DIR}/engine/datasetops/rename_op.cc
        # TODO ${DATASET_DIR}/engine/datasetops/build_vocab_op.cc
        ${DATASET_DIR}/engine/datasetops/take_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/device_queue_op.cc
        ${DATASET_DIR}/engine/datasetops/project_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/cache_merge_op.cc
        ${DATASET_DIR}/engine/datasetops/batch_op.cc
        ${DATASET_DIR}/engine/datasetops/repeat_op.cc
        ${DATASET_DIR}/engine/datasetops/dataset_op.cc
        ${DATASET_DIR}/engine/datasetops/skip_op.cc
        ${DATASET_DIR}/engine/datasetops/build_sentence_piece_vocab_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/barrier_op.cc
        ${DATASET_DIR}/engine/datasetops/shuffle_op.cc
        ${DATASET_DIR}/engine/datasetops/epoch_ctrl_op.cc
        ${DATASET_DIR}/engine/datasetops/map_op/map_op.cc
        ${DATASET_DIR}/engine/datasetops/map_op/cpu_map_job.cc
        ${DATASET_DIR}/engine/datasetops/map_op/gpu_map_job.cc
        ${DATASET_DIR}/engine/datasetops/bucket_batch_by_length_op.cc
        ${DATASET_DIR}/engine/datasetops/zip_op.cc
        ${DATASET_DIR}/engine/datasetops/filter_op.cc
        ${DATASET_DIR}/engine/datasetops/pipeline_op.cc
        # disable ${DATASET_DIR}/engine/datasetops/cache_lookup_op.cc
        ${DATASET_DIR}/engine/runtime_context.cc
        # disable ${DATASET_DIR}/engine/ir/cache/dataset_cache.cc
        # disable ${DATASET_DIR}/engine/ir/cache/pre_built_dataset_cache.cc
        # disable ${DATASET_DIR}/engine/ir/cache/dataset_cache_impl.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/usps_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/manifest_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/mnist_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/squad_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/lfw_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/places365_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/speech_commands_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/fashion_mnist_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/kitti_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/random_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/voc_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/cifar10_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/yahoo_answers_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/csv_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/cifar100_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/cmu_arctic_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/lsun_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/lj_speech_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/tedlium_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/stl10_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/div2k_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/image_folder_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/gtzan_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/caltech256_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/imdb_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/celeba_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/coco_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/iwslt2017_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/en_wik9_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/conll2000_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/fake_image_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/flickr_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/album_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/pk_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/sequential_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/samplers_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/random_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/subset_random_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/prebuilt_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/mindrecord_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/weighted_random_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/distributed_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/skip_first_epoch_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/samplers/subset_sampler_ir.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/semeion_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/iwslt2016_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/dbpedia_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/ag_news_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/emnist_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/qmnist_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/amazon_review_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/kmnist_node.cc
        # diable ${DATASET_DIR}/engine/ir/datasetops/source/generator_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/wiki_text_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/sogou_news_node.cc
        # TODO ${DATASET_DIR}/engine/ir/datasetops/source/tf_record_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/penn_treebank_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/yes_no_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/yelp_review_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/clue_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/minddata_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/wider_face_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/text_file_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/multi30k_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/omniglot_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/udpos_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/photo_tour_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/libri_tts_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/sbu_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/source/cityscapes_node.cc
        # disable ${DATASET_DIR}/engine/ir/datasetops/transfer_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/zip_node.cc
        # disable ${DATASET_DIR}/engine/ir/datasetops/cache_lookup_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/bucket_batch_by_length_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/batch_node.cc
        # TODO ${DATASET_DIR}/engine/ir/datasetops/build_vocab_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/take_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/project_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/repeat_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/map_node.cc
        # disable ${DATASET_DIR}/engine/ir/datasetops/cache_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/build_sentence_piece_vocab_node.cc
        # disable ${DATASET_DIR}/engine/ir/datasetops/sync_wait_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/root_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/skip_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/concat_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/dataset_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/epoch_ctrl_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/shuffle_node.cc
        # disable ${DATASET_DIR}/engine/ir/datasetops/cache_merge_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/rename_node.cc
        ${DATASET_DIR}/engine/ir/datasetops/filter_node.cc
        ${DATASET_DIR}/engine/tree_adapter_lite.cc
        ${DATASET_DIR}/engine/dataset_iterator.cc
        # kernels
        ${DATASET_DIR}/kernels/image/cut_out_op.cc
        ${DATASET_DIR}/kernels/image/bounding_box.cc
        ${DATASET_DIR}/kernels/image/cutmix_batch_op.cc
        ${DATASET_DIR}/kernels/image/posterize_op.cc
        ${DATASET_DIR}/kernels/image/gaussian_blur_op.cc
        ${DATASET_DIR}/kernels/image/exif_utils.cc
        ${DATASET_DIR}/kernels/image/random_vertical_flip_with_bbox_op.cc
        ${DATASET_DIR}/kernels/image/random_resize_op.cc
        ${DATASET_DIR}/kernels/image/resize_op.cc
        # ${DATASET_DIR}/kernels/image/lite_cv/canny.cc
        # ${DATASET_DIR}/kernels/image/lite_cv/gaussian_blur.cc
        ${DATASET_DIR}/kernels/image/lite_cv/lite_mat.cc
        # ${DATASET_DIR}/kernels/image/lite_cv/image_process.cc
        # ${DATASET_DIR}/kernels/image/lite_cv/warp_affine.cc
        ${DATASET_DIR}/kernels/image/random_vertical_flip_op.cc
        ${DATASET_DIR}/kernels/image/random_posterize_op.cc
        ${DATASET_DIR}/kernels/image/random_crop_op.cc
        ${DATASET_DIR}/kernels/image/random_color_op.cc
        ${DATASET_DIR}/kernels/image/auto_augment_op.cc
        ${DATASET_DIR}/kernels/image/equalize_op.cc
        ${DATASET_DIR}/kernels/image/resize_preserve_ar_op.cc
        ${DATASET_DIR}/kernels/image/random_solarize_op.cc
        ${DATASET_DIR}/kernels/image/crop_op.cc
        # delete ${DATASET_DIR}/kernels/image/lite_image_utils.cc
        ${DATASET_DIR}/kernels/image/hwc_to_chw_op.cc
        ${DATASET_DIR}/kernels/image/convert_color_op.cc
        ${DATASET_DIR}/kernels/image/mixup_batch_op.cc
        ${DATASET_DIR}/kernels/image/rgb_to_gray_op.cc
        ${DATASET_DIR}/kernels/image/random_rotation_op.cc
        ${DATASET_DIR}/kernels/image/random_color_adjust_op.cc
        ${DATASET_DIR}/kernels/image/vertical_flip_op.cc
        ${DATASET_DIR}/kernels/image/random_crop_decode_resize_op.cc
        ${DATASET_DIR}/kernels/image/horizontal_flip_op.cc
        ${DATASET_DIR}/kernels/image/invert_op.cc
        ${DATASET_DIR}/kernels/image/random_select_subpolicy_op.cc
        ${DATASET_DIR}/kernels/image/adjust_gamma_op.cc
        ${DATASET_DIR}/kernels/image/rescale_op.cc
        ${DATASET_DIR}/kernels/image/center_crop_op.cc
        ${DATASET_DIR}/kernels/image/normalize_op.cc
        ${DATASET_DIR}/kernels/image/rgba_to_bgr_op.cc
        ${DATASET_DIR}/kernels/image/pad_op.cc
        ${DATASET_DIR}/kernels/image/image_utils.cc
        ${DATASET_DIR}/kernels/image/random_adjust_sharpness_op.cc
        ${DATASET_DIR}/kernels/image/slice_patches_op.cc
        ${DATASET_DIR}/kernels/image/rgba_to_rgb_op.cc
        ${DATASET_DIR}/kernels/image/solarize_op.cc
        ${DATASET_DIR}/kernels/image/random_crop_and_resize_op.cc
        ${DATASET_DIR}/kernels/image/random_resize_with_bbox_op.cc
        ${DATASET_DIR}/kernels/image/random_equalize_op.cc
        ${DATASET_DIR}/kernels/image/swap_red_blue_op.cc
        ${DATASET_DIR}/kernels/image/auto_contrast_op.cc
        ${DATASET_DIR}/kernels/image/random_crop_and_resize_with_bbox_op.cc
        ${DATASET_DIR}/kernels/image/random_invert_op.cc
        ${DATASET_DIR}/kernels/image/random_sharpness_op.cc
        ${DATASET_DIR}/kernels/image/random_lighting_op.cc
        ${DATASET_DIR}/kernels/image/normalize_pad_op.cc
        ${DATASET_DIR}/kernels/image/affine_op.cc
        ${DATASET_DIR}/kernels/image/random_crop_with_bbox_op.cc
        ${DATASET_DIR}/kernels/image/random_horizontal_flip_with_bbox_op.cc
        ${DATASET_DIR}/kernels/image/random_auto_contrast_op.cc
        ${DATASET_DIR}/kernels/image/to_tensor_op.cc
        ${DATASET_DIR}/kernels/image/rotate_op.cc
        ${DATASET_DIR}/kernels/image/random_affine_op.cc
        ${DATASET_DIR}/kernels/image/rgb_to_bgr_op.cc
        ${DATASET_DIR}/kernels/image/resize_cubic_op.cc
        ${DATASET_DIR}/kernels/image/math_utils.cc
        ${DATASET_DIR}/kernels/image/bounding_box_augment_op.cc
        ${DATASET_DIR}/kernels/image/sharpness_op.cc
        ${DATASET_DIR}/kernels/image/decode_op.cc
        ${DATASET_DIR}/kernels/image/resize_with_bbox_op.cc
        ${DATASET_DIR}/kernels/image/random_horizontal_flip_op.cc
        ${DATASET_DIR}/kernels/image/uniform_aug_op.cc
        ${DATASET_DIR}/kernels/tensor_op.cc
        ${DATASET_DIR}/kernels/data/mask_op.cc
        ${DATASET_DIR}/kernels/data/to_float16_op.cc
        ${DATASET_DIR}/kernels/data/compose_op.cc
        ${DATASET_DIR}/kernels/data/random_choice_op.cc
        ${DATASET_DIR}/kernels/data/unique_op.cc
        ${DATASET_DIR}/kernels/data/data_utils.cc
        ${DATASET_DIR}/kernels/data/type_cast_op.cc
        ${DATASET_DIR}/kernels/data/one_hot_op.cc
        ${DATASET_DIR}/kernels/data/random_apply_op.cc
        ${DATASET_DIR}/kernels/data/duplicate_op.cc
        ${DATASET_DIR}/kernels/data/concatenate_op.cc
        ${DATASET_DIR}/kernels/data/slice_op.cc
        ${DATASET_DIR}/kernels/data/pad_end_op.cc
        ${DATASET_DIR}/kernels/data/fill_op.cc
        # disable ${DATASET_DIR}/kernels/py_func_op.cc
        ${DATASET_DIR}/kernels/ir/vision/random_crop_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/resize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_affine_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/swap_red_blue_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/rotate_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_invert_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_select_subpolicy_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_lighting_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_solarize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/rgb_to_gray_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/decode_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/normalize_pad_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/rescale_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/mixup_batch_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/pad_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/resize_with_bbox_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_posterize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_color_adjust_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/uniform_aug_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_equalize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_rotation_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/convert_color_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/center_crop_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/horizontal_flip_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_crop_decode_resize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/crop_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/normalize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/invert_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/hwc_to_chw_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_horizontal_flip_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_resized_crop_with_bbox_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/to_tensor_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/gaussian_blur_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/cutout_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_crop_with_bbox_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/cutmix_batch_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_resized_crop_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/rgba_to_rgb_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/vertical_flip_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/equalize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/adjust_gamma_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/auto_augment_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/rgba_to_bgr_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_adjust_sharpness_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_auto_contrast_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/slice_patches_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_vertical_flip_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_resize_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_vertical_flip_with_bbox_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_horizontal_flip_with_bbox_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_sharpness_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/affine_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/bounding_box_augment_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_resize_with_bbox_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/rgb_to_bgr_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/random_color_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/auto_contrast_ir.cc
        ${DATASET_DIR}/kernels/ir/vision/resize_preserve_ar_ir.cc
        ${DATASET_DIR}/kernels/ir/validators.cc
        ${DATASET_DIR}/kernels/ir/data/transforms_ir.cc
        # disable ${DATASET_DIR}/kernels/plugin_op.cc
        ${DATASET_DIR}/kernels/c_func_op.cc
        # text
        ${DATASET_DIR}/text/kernels/normalize_utf8_op.cc
        ${DATASET_DIR}/text/kernels/wordpiece_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/lookup_op.cc
        ${DATASET_DIR}/text/kernels/filter_wikipedia_xml_op.cc
        ${DATASET_DIR}/text/kernels/bert_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/basic_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/to_vectors_op.cc
        ${DATASET_DIR}/text/kernels/unicode_char_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/sliding_window_op.cc
        ${DATASET_DIR}/text/kernels/data_utils.cc
        ${DATASET_DIR}/text/kernels/sentence_piece_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/unicode_script_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/jieba_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/regex_tokenizer_op.cc
        ${DATASET_DIR}/text/kernels/regex_replace_op.cc
        ${DATASET_DIR}/text/kernels/ngram_op.cc
        ${DATASET_DIR}/text/kernels/to_number_op.cc
        ${DATASET_DIR}/text/kernels/case_fold_op.cc
        ${DATASET_DIR}/text/kernels/truncate_sequence_pair_op.cc
        ${DATASET_DIR}/text/kernels/whitespace_tokenizer_op.cc
        ${DATASET_DIR}/text/fast_text.cc
        ${DATASET_DIR}/text/vocab.cc
        ${DATASET_DIR}/text/vectors.cc
        ${DATASET_DIR}/text/ir/kernels/text_ir.cc
        ${DATASET_DIR}/text/ir/validators.cc
        ${DATASET_DIR}/text/char_n_gram.cc
        ${DATASET_DIR}/text/glove.cc
        ${DATASET_DIR}/text/sentence_piece_vocab.cc
        # utils
        ${DATASET_DIR}/util/slice.cc
        ${DATASET_DIR}/util/memory_pool.cc
        ${DATASET_DIR}/util/path.cc
        ${DATASET_DIR}/util/semaphore.cc
        ${DATASET_DIR}/util/json_helper.cc
        ${DATASET_DIR}/util/sig_handler.cc
        ${DATASET_DIR}/util/cond_var.cc
        ${DATASET_DIR}/util/task.cc
        ${DATASET_DIR}/util/validators.cc
        ${DATASET_DIR}/util/wait_post.cc
        ${DATASET_DIR}/util/lock.cc
        ${DATASET_DIR}/util/numa_interface.cc
        ${DATASET_DIR}/util/intrp_service.cc
        ${DATASET_DIR}/util/arena.cc
        ${DATASET_DIR}/util/services.cc
        ${DATASET_DIR}/util/status.cc
        ${DATASET_DIR}/util/task_manager.cc
        ${DATASET_DIR}/util/service.cc
        ${DATASET_DIR}/util/buddy.cc
        ${DATASET_DIR}/util/circular_pool.cc
        # disable ${DATASET_DIR}/util/rdr.cc
        ${EXAMPLE_SRCS}
        ${FEATURE_SRCS}
        ${CACHE_GRPC_SRCS}
        # mindrecord src files
        ${MINDRECORD_DIR}/common/shard_utils.cc
        ${MINDRECORD_DIR}/io/shard_index_generator.cc
        ${MINDRECORD_DIR}/io/shard_reader.cc
        ${MINDRECORD_DIR}/io/shard_segment.cc
        ${MINDRECORD_DIR}/io/shard_writer.cc
        ${MINDRECORD_DIR}/meta/shard_category.cc
        ${MINDRECORD_DIR}/meta/shard_column.cc
        ${MINDRECORD_DIR}/meta/shard_distributed_sample.cc
        ${MINDRECORD_DIR}/meta/shard_header.cc
        ${MINDRECORD_DIR}/meta/shard_index.cc
        ${MINDRECORD_DIR}/meta/shard_page.cc
        ${MINDRECORD_DIR}/meta/shard_pk_sample.cc
        ${MINDRECORD_DIR}/meta/shard_sample.cc
        ${MINDRECORD_DIR}/meta/shard_schema.cc
        ${MINDRECORD_DIR}/meta/shard_sequential_sample.cc
        ${MINDRECORD_DIR}/meta/shard_shuffle.cc
        ${MINDRECORD_DIR}/meta/shard_statistics.cc
        ${MINDRECORD_DIR}/meta/shard_task_list.cc
        )

    # Ascend310
    if(MSLITE_ENABLE_ACL)
        set(MINDDATA_FULL_SRC
            ${MINDDATA_FULL_SRC}
            ${DATASET_DIR}/core/ascend_resource.cc
            ${DATASET_DIR}/kernels/ir/vision/ascend_vision_ir.cc
            ${DATASET_DIR}/kernels/image/dvpp/dvpp_decode_png_op.cc
            ${DATASET_DIR}/kernels/image/dvpp/dvpp_crop_jpeg_op.cc
            ${DATASET_DIR}/kernels/image/dvpp/dvpp_decode_resize_jpeg_op.cc
            ${DATASET_DIR}/kernels/image/dvpp/utils/DvppCommon.cc
            ${DATASET_DIR}/kernels/image/dvpp/utils/MDAclProcess.cc
            ${DATASET_DIR}/kernels/image/dvpp/utils/ResourceManager.cc
            ${DATASET_DIR}/kernels/image/dvpp/dvpp_resize_jpeg_op.cc
            ${DATASET_DIR}/kernels/image/dvpp/dvpp_normalize_op.cc
            ${DATASET_DIR}/kernels/image/dvpp/dvpp_decode_resize_crop_jpeg_op.cc
            ${DATASET_DIR}/kernels/image/dvpp/dvpp_decode_jpeg_op.cc
            )
    endif()

    add_library(minddata-obj OBJECT
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/log.cc
            ${CORE_DIR}/utils/ms_utils.cc
            ${MINDDATA_FULL_SRC}
            )

    add_dependencies(minddata-obj fbs_src)
    add_dependencies(minddata-obj generated_engine_files)

    add_library(minddata SHARED $<TARGET_OBJECTS:minddata-obj>)
    add_library(minddata_static STATIC $<TARGET_OBJECTS:minddata-obj>)
    set_target_properties(minddata_static PROPERTIES OUTPUT_NAME "minddata")

    find_package(Threads REQUIRED)
    target_link_libraries(minddata
        securec
        mindspore::jpeg_turbo
        mindspore::opencv_core
        mindspore::opencv_imgcodecs
        mindspore::opencv_imgproc
        mindspore::turbojpeg
        mindspore::json
        mindspore::tinyxml2
        mindspore::sentencepiece
        mindspore::sentencepiece_train
        mindspore::protobuf
        mindspore::icuuc
        mindspore::icudata
        mindspore::icui18n
        mindspore::sqlite
        # mindspore-utils
        Threads::Threads
        )
    target_link_libraries(minddata_static
        securec
        mindspore::jpeg_turbo
        mindspore::opencv_core
        mindspore::opencv_imgcodecs
        mindspore::opencv_imgproc
        mindspore::turbojpeg
        mindspore::json
        mindspore::tinyxml2
        mindspore::sentencepiece
        mindspore::sentencepiece_train
        mindspore::protobuf
        mindspore::icuuc
        mindspore::icudata
        mindspore::icui18n
        mindspore::sqlite
        # mindspore-utils
        Threads::Threads
        )

    if(PLATFORM_ARM32 OR PLATFORM_ARM64)
        target_link_libraries(minddata log)
        target_link_libraries(minddata_static log)
    endif()
elseif(MSLITE_MINDDATA_IMPLEMENT STREQUAL "lite_cv")  # compile libminddata-lite.so
    message(STATUS "Compile minddata in [${MSLITE_MINDDATA_IMPLEMENT}] mode, ENABLE_ANDROID: ${ENABLE_ANDROID}")
    include_directories("${MINDDATA_DIR}")
    include_directories("${MINDDATA_DIR}/kernels/image")
    include_directories("${MINDDATA_DIR}/liteapi")
    include_directories("${TOP_DIR}")

    set(MINDDATA_FULL_SRC
        ${TOP_DIR}/mindspore/lite/src/runtime/cxx_api/types.cc
        ${TOP_DIR}/mindspore/lite/src/runtime/cxx_api/tensor_utils.cc
        ${TOP_DIR}/mindspore/lite/src/runtime/cxx_api/tensor/tensor_impl.cc
        ${TOP_DIR}/mindspore/lite/src/tensor.cc
        ${TOP_DIR}/mindspore/lite/src/common/utils.cc
        ${TOP_DIR}/mindspore/lite/src/common/string_util.cc
        ${CORE_DIR}/utils/status.cc
        ${MINDDATA_DIR}/api/datasets.cc
        ${MINDDATA_DIR}/kernels/data/data_utils.cc
        ${MINDDATA_DIR}/api/samplers.cc
        ${MINDDATA_DIR}/api/iterator.cc
        ${MINDDATA_DIR}/api/data_helper.cc
        ${MINDDATA_DIR}/api/execute.cc
        ${MINDDATA_DIR}/core/de_tensor.cc
        ${MINDDATA_DIR}/core/tensor_shape.cc
        ${MINDDATA_DIR}/util/memory_pool.cc
        ${MINDDATA_DIR}/core/config_manager.cc
        ${MINDDATA_DIR}/core/data_type.cc
        ${MINDDATA_DIR}/core/tensor_helpers.cc
        ${MINDDATA_DIR}/core/tensor.cc
        ${MINDDATA_DIR}/core/global_context.cc
        ${MINDDATA_DIR}/core/client.cc
        ${MINDDATA_DIR}/engine/tree_adapter_lite.cc
        ${MINDDATA_DIR}/engine/tree_modifier.cc
        ${MINDDATA_DIR}/engine/consumers/pull_based_tree_consumer.cc
        ${MINDDATA_DIR}/engine/consumers/tree_consumer.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/dataset_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/epoch_ctrl_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/batch_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/map_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/root_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/repeat_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/project_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/shuffle_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/skip_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/album_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/mnist_node.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/distributed_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/pk_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/prebuilt_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/random_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/samplers_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/sequential_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/skip_first_epoch_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/subset_random_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/subset_sampler_ir.cc
        ${MINDDATA_DIR}/engine/ir/datasetops/source/samplers/weighted_random_sampler_ir.cc
        ${MINDDATA_DIR}/engine/datasetops/dataset_op.cc
        ${MINDDATA_DIR}/engine/datasetops/repeat_op.cc
        ${MINDDATA_DIR}/engine/datasetops/epoch_ctrl_op.cc
        # disable ${MINDDATA_DIR}/engine/datasetops/device_queue_op.cc
        ${MINDDATA_DIR}/engine/datasetops/project_op.cc
        ${MINDDATA_DIR}/engine/datasetops/shuffle_op.cc
        ${MINDDATA_DIR}/engine/datasetops/skip_op.cc
        ${MINDDATA_DIR}/engine/datasetops/pipeline_op.cc
        ${MINDDATA_DIR}/engine/datasetops/batch_op.cc
        ${MINDDATA_DIR}/engine/datasetops/map_op/map_op.cc
        ${MINDDATA_DIR}/engine/datasetops/map_op/cpu_map_job.cc
        ${MINDDATA_DIR}/engine/datasetops/source/album_op.cc
        ${MINDDATA_DIR}/engine/datasetops/source/mnist_op.cc
        ${MINDDATA_DIR}/engine/datasetops/source/mappable_leaf_op.cc
        ${MINDDATA_DIR}/engine/datasetops/source/io_block.cc
        ${MINDDATA_DIR}/engine/opt/pre/add_skip_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/getter_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/input_validation_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/cache_validation_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/node_removal_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/epoch_ctrl_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/deep_copy_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/skip_pushdown_pass.cc
        # disable ${MINDDATA_DIR}/engine/opt/post/auto_worker_pass.cc
        ${MINDDATA_DIR}/engine/opt/pass.cc
        # disable ${MINDDATA_DIR}/engine/perf/auto_tune.cc
        ${MINDDATA_DIR}/engine/perf/profiling.cc
        ${MINDDATA_DIR}/engine/perf/monitor.cc
        # disable ${MINDDATA_DIR}/engine/perf/device_queue_tracing.cc
        ${MINDDATA_DIR}/engine/perf/connector_size.cc
        ${MINDDATA_DIR}/engine/perf/dataset_iterator_tracing.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/subset_sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/distributed_sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/pk_sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/random_sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/sequential_sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/skip_first_epoch_sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/subset_random_sampler.cc
        ${MINDDATA_DIR}/engine/datasetops/source/sampler/weighted_random_sampler.cc
        ${MINDDATA_DIR}/engine/runtime_context.cc
        ${MINDDATA_DIR}/engine/tree_adapter.cc
        ${MINDDATA_DIR}/engine/execution_tree.cc
        ${MINDDATA_DIR}/engine/dataset_iterator.cc
        ${MINDDATA_DIR}/core/tensor_row.cc
        ${MINDDATA_DIR}/api/vision.cc
        ${MINDDATA_DIR}/api/transforms.cc
        ${MINDDATA_DIR}/util/path.cc
        ${MINDDATA_DIR}/util/status.cc
        ${MINDDATA_DIR}/util/service.cc
        ${MINDDATA_DIR}/util/json_helper.cc
        ${MINDDATA_DIR}/util/cond_var.cc
        ${MINDDATA_DIR}/engine/data_schema.cc
        ${MINDDATA_DIR}/kernels/tensor_op.cc
        ${MINDDATA_DIR}/kernels/image/affine_op.cc
        ${MINDDATA_DIR}/kernels/image/lite_image_utils.cc
        ${MINDDATA_DIR}/kernels/image/center_crop_op.cc
        ${MINDDATA_DIR}/kernels/image/crop_op.cc
        ${MINDDATA_DIR}/kernels/image/decode_op.cc
        ${MINDDATA_DIR}/kernels/image/gaussian_blur_op.cc
        ${MINDDATA_DIR}/kernels/image/hwc_to_chw_op.cc
        ${MINDDATA_DIR}/kernels/image/normalize_op.cc
        ${MINDDATA_DIR}/kernels/image/resize_op.cc
        ${MINDDATA_DIR}/kernels/image/resize_preserve_ar_op.cc
        ${MINDDATA_DIR}/kernels/image/rgb_to_bgr_op.cc
        ${MINDDATA_DIR}/kernels/image/rgb_to_gray_op.cc
        ${MINDDATA_DIR}/kernels/image/rotate_op.cc
        ${MINDDATA_DIR}/kernels/image/random_affine_op.cc
        ${MINDDATA_DIR}/kernels/image/math_utils.cc
        ${MINDDATA_DIR}/kernels/data/compose_op.cc
        ${MINDDATA_DIR}/kernels/data/duplicate_op.cc
        ${MINDDATA_DIR}/kernels/data/one_hot_op.cc
        ${MINDDATA_DIR}/kernels/data/random_apply_op.cc
        ${MINDDATA_DIR}/kernels/data/random_choice_op.cc
        ${MINDDATA_DIR}/kernels/data/type_cast_op.cc
        ${MINDDATA_DIR}/kernels/image/exif_utils.cc
        ${MINDDATA_DIR}/kernels/ir/validators.cc
        ${MINDDATA_DIR}/kernels/ir/data/transforms_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/affine_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/auto_contrast_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/bounding_box_augment_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/center_crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/cutmix_batch_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/cutout_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/decode_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/equalize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/gaussian_blur_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/hwc_to_chw_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/invert_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/mixup_batch_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/normalize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/normalize_pad_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/pad_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_affine_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_color_adjust_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_color_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_crop_decode_resize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_crop_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_horizontal_flip_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_horizontal_flip_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_posterize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resized_crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resized_crop_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resize_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_rotation_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_select_subpolicy_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_sharpness_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_solarize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_vertical_flip_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_vertical_flip_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rescale_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/resize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/resize_preserve_ar_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/resize_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rgb_to_bgr_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rgb_to_gray_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rgba_to_bgr_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rgba_to_rgb_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rotate_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/swap_red_blue_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/uniform_aug_ir.cc
        ${MINDDATA_DIR}/callback/callback_manager.cc
        ${MINDDATA_DIR}/util/task_manager.cc
        ${MINDDATA_DIR}/util/services.cc
        ${MINDDATA_DIR}/util/wait_post.cc
        ${MINDDATA_DIR}/util/task.cc
        ${MINDDATA_DIR}/util/circular_pool.cc
        ${MINDDATA_DIR}/util/lock.cc
        ${MINDDATA_DIR}/util/wait_post.cc
        ${MINDDATA_DIR}/util/intrp_service.cc
        ${MINDDATA_DIR}/util/arena.cc
        )

    add_library(minddata-lite-obj OBJECT
            ${MINDDATA_KERNELS_IMAGE_LITE_CV_FILES}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/log.cc
            ${CORE_DIR}/utils/ms_utils.cc
            ${MINDDATA_FULL_SRC}
            )
    add_dependencies(minddata-lite-obj fbs_src)

    add_library(minddata-lite SHARED $<TARGET_OBJECTS:minddata-lite-obj>)
    add_library(minddata-lite_static STATIC $<TARGET_OBJECTS:minddata-lite-obj>)
    set_target_properties(minddata-lite_static PROPERTIES OUTPUT_NAME "minddata-lite")

    find_package(Threads REQUIRED)
    target_link_libraries(minddata-lite
        securec
        mindspore::jpeg_turbo
        mindspore::turbojpeg
        mindspore::json
        Threads::Threads
        )
    target_link_libraries(minddata-lite_static
        securec
        mindspore::jpeg_turbo
        mindspore::turbojpeg
        mindspore::json
        Threads::Threads
        )

    # ref: https://github.com/android/ndk/issues/1202
    if(PLATFORM_ARM32)
        file(GLOB_RECURSE LIBCLANG_RT_LIB $ENV{ANDROID_NDK}/libclang_rt.builtins-arm-android.a)
        if(LIBCLANG_RT_LIB STREQUAL "")
            MESSAGE(FATAL_ERROR "Cannot find libclang_rt.builtins-arm-androi2d.a in $ENV{ANDROID_NDK}")
        endif()
        target_link_libraries(minddata-lite ${LIBCLANG_RT_LIB})
        target_link_libraries(minddata-lite_static ${LIBCLANG_RT_LIB})
    endif()

    if(PLATFORM_ARM32 OR PLATFORM_ARM64)
        target_link_libraries(minddata-lite log)
        target_link_libraries(minddata-lite_static log)
    endif()
elseif(MSLITE_MINDDATA_IMPLEMENT STREQUAL "wrapper")
    include_directories("${MINDDATA_DIR}/kernels/image")
    include_directories("${MINDDATA_DIR}/util")
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/wrapper)
    set(MINDDATA_TODAPI_SRC
            ${MINDDATA_DIR}/core/tensor_shape.cc
            ${MINDDATA_DIR}/core/tensor.cc
            ${MINDDATA_DIR}/core/config_manager.cc
            ${MINDDATA_DIR}/core/data_type.cc
            ${MINDDATA_DIR}/core/tensor_helpers.cc
            ${MINDDATA_DIR}/core/global_context.cc
            ${MINDDATA_DIR}/core/tensor_row.cc
            ${MINDDATA_DIR}/core/de_tensor.cc
            ${MINDDATA_DIR}/api/vision.cc
            ${MINDDATA_DIR}/api/data_helper.cc
            ${MINDDATA_DIR}/api/execute.cc
            ${MINDDATA_DIR}/api/transforms.cc
            ${MINDDATA_DIR}/util/path.cc
            ${MINDDATA_DIR}/util/status.cc
            ${MINDDATA_DIR}/util/json_helper.cc
            ${MINDDATA_DIR}/util/memory_pool.cc
            ${MINDDATA_DIR}/engine/data_schema.cc
            ${MINDDATA_DIR}/kernels/tensor_op.cc
            ${MINDDATA_DIR}/kernels/image/lite_image_utils.cc
            ${MINDDATA_DIR}/kernels/image/center_crop_op.cc
            ${MINDDATA_DIR}/kernels/image/crop_op.cc
            ${MINDDATA_DIR}/kernels/image/hwc_to_chw_op.cc
            ${MINDDATA_DIR}/kernels/image/normalize_op.cc
            ${MINDDATA_DIR}/kernels/image/resize_op.cc
            ${MINDDATA_DIR}/kernels/image/resize_preserve_ar_op.cc
            ${MINDDATA_DIR}/kernels/image/rgb_to_gray_op.cc
            ${MINDDATA_DIR}/kernels/image/rotate_op.cc
            ${MINDDATA_DIR}/kernels/data/compose_op.cc
            ${MINDDATA_DIR}/kernels/data/duplicate_op.cc
            ${MINDDATA_DIR}/kernels/data/one_hot_op.cc
            ${MINDDATA_DIR}/kernels/data/random_apply_op.cc
            ${MINDDATA_DIR}/kernels/data/random_choice_op.cc
            ${MINDDATA_DIR}/kernels/data/type_cast_op.cc
            ${MINDDATA_DIR}/kernels/data/data_utils.cc
            ${MINDDATA_DIR}/kernels/image/exif_utils.cc
            ${MINDDATA_DIR}/kernels/ir/validators.cc
            ${MINDDATA_DIR}/kernels/ir/data/transforms_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/affine_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/auto_contrast_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/bounding_box_augment_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/center_crop_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/crop_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/cutmix_batch_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/cutout_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/decode_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/equalize_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/hwc_to_chw_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/invert_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/mixup_batch_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/normalize_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/normalize_pad_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/pad_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_affine_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_color_adjust_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_color_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_crop_decode_resize_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_crop_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_crop_with_bbox_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_horizontal_flip_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_horizontal_flip_with_bbox_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_posterize_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_resized_crop_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_resized_crop_with_bbox_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_resize_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_resize_with_bbox_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_rotation_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_select_subpolicy_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_sharpness_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_solarize_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_vertical_flip_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/random_vertical_flip_with_bbox_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/rescale_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/resize_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/resize_preserve_ar_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/resize_with_bbox_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/rgba_to_bgr_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/rgba_to_rgb_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/rgb_to_gray_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/rotate_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/swap_red_blue_ir.cc
            ${MINDDATA_DIR}/kernels/ir/vision/uniform_aug_ir.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/wrapper/MDToDApi.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/wrapper/album_op_android.cc
            )

    set(MINDSPORE_LITE_CXXAPI_SRC
            ${CORE_DIR}/utils/status.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/runtime/cxx_api/types.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/tensor.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/utils.cc
            )

    add_library(minddata-lite SHARED
            ${MINDDATA_KERNELS_IMAGE_LITE_CV_FILES}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/log.cc
            ${CORE_DIR}/utils/ms_utils.cc
            ${MINDDATA_TODAPI_SRC}
            ${MINDSPORE_LITE_CXXAPI_SRC}
            )

    add_dependencies(minddata-lite fbs_src)

    find_package(Threads REQUIRED)
    target_link_libraries(minddata-lite
            securec
            mindspore::jpeg_turbo
            mindspore::turbojpeg
            mindspore::json
            Threads::Threads
            )

    # ref: https://github.com/android/ndk/issues/1202
    if(PLATFORM_ARM32)
        file(GLOB_RECURSE LIBCLANG_RT_LIB $ENV{ANDROID_NDK}/libclang_rt.builtins-arm-android.a)

        if(LIBCLANG_RT_LIB STREQUAL "")
            MESSAGE(FATAL_ERROR "Cannot find libclang_rt.builtins-arm-androi2d.a in $ENV{ANDROID_NDK}")
        endif()

        target_link_libraries(minddata-lite ${LIBCLANG_RT_LIB})
        target_link_libraries(minddata-lite_static ${LIBCLANG_RT_LIB})
    endif()

    if(PLATFORM_ARM32 OR PLATFORM_ARM64)
        target_link_libraries(minddata-lite log)
        target_link_libraries(minddata-lite_static log)
    endif()
elseif(MSLITE_MINDDATA_IMPLEMENT STREQUAL "lite")
    list(REMOVE_ITEM MINDDATA_CORE_SRC_FILES "${MINDDATA_DIR}/core/client.cc")
    list(REMOVE_ITEM MINDDATA_KERNELS_SRC_FILES "${MINDDATA_DIR}/kernels/py_func_op.cc")
    add_library(minddata_eager_mid OBJECT
        ${MINDDATA_DIR}/core/de_tensor.cc
        ${MINDDATA_DIR}/api/execute.cc
        )
    list(REMOVE_ITEM MINDDATA_CORE_SRC_FILES
        "${MINDDATA_DIR}/core/cv_tensor.cc"
        )

    list(REMOVE_ITEM MINDDATA_KERNELS_IMAGE_SRC_FILES
        "${MINDDATA_DIR}/kernels/image/affine_op.cc"
        "${MINDDATA_DIR}/kernels/image/auto_contrast_op.cc"
        "${MINDDATA_DIR}/kernels/image/bounding_box_op.cc"
        "${MINDDATA_DIR}/kernels/image/bounding_box_augment_op.cc"
        "${MINDDATA_DIR}/kernels/image/center_crop_op.cc"
        "${MINDDATA_DIR}/kernels/image/concatenate_op.cc"
        "${MINDDATA_DIR}/kernels/image/cut_out_op.cc"
        "${MINDDATA_DIR}/kernels/image/cutmix_batch_op.cc"
        "${MINDDATA_DIR}/kernels/image/equalize_op.cc"
        "${MINDDATA_DIR}/kernels/image/hwc_to_chw_op.cc"
        "${MINDDATA_DIR}/kernels/image/image_utils.cc"
        "${MINDDATA_DIR}/kernels/image/invert_op.cc"
        "${MINDDATA_DIR}/kernels/image/mixup_batch_op.cc"
        "${MINDDATA_DIR}/kernels/image/pad_op.cc"
        "${MINDDATA_DIR}/kernels/image/posterize_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_affine_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_color_adjust_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_crop_and_resize_with_bbox_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_crop_decode_resize_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_crop_and_resize_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_crop_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_crop_with_bbox_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_horizontal_flip_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_horizontal_flip_with_bbox_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_posterize_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_resize_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_rotation_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_select_subpolicy_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_solarize_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_vertical_flip_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_vertical_flip_with_bbox_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_sharpness_op.cc"
        "${MINDDATA_DIR}/kernels/image/rescale_op.cc"
        "${MINDDATA_DIR}/kernels/image/resize_preserve_ar_op.cc"
        "${MINDDATA_DIR}/kernels/image/rgb_to_gray_op.cc"
        "${MINDDATA_DIR}/kernels/image/rgba_to_bgr_op.cc"
        "${MINDDATA_DIR}/kernels/image/rgba_to_rgb_op.cc"
        "${MINDDATA_DIR}/kernels/image/sharpness_op.cc"
        "${MINDDATA_DIR}/kernels/image/solarize_op.cc"
        "${MINDDATA_DIR}/kernels/image/swap_red_blue_op.cc"
        "${MINDDATA_DIR}/kernels/image/uniform_aug_op.cc"
        "${MINDDATA_DIR}/kernels/image/resize_with_bbox_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_resize_with_bbox_op.cc"
        "${MINDDATA_DIR}/kernels/image/random_color_op.cc"
        )

    add_library(minddata-lite SHARED
        ${MINDDATA_CORE_SRC_FILES}
        ${MINDDATA_KERNELS_SRC_FILES}
        ${MINDDATA_KERNELS_IMAGE_LITE_CV_FILES}
        ${MINDDATA_KERNELS_IMAGE_SRC_FILES}
        ${MINDDATA_KERNELS_DATA_SRC_FILES}
        ${MINDDATA_DIR}/util/status.cc
        ${MINDDATA_DIR}/util/memory_pool.cc
        ${MINDDATA_DIR}/util/path.cc
        ${MINDDATA_DIR}/api/transforms.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/log.cc
        ${CORE_DIR}/utils/ms_utils.cc
        ${MINDDATA_DIR}/kernels/ir/validators.cc
        ${MINDDATA_DIR}/kernels/ir/data/transforms_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/affine_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/auto_contrast_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/bounding_box_augment_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/center_crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/cutmix_batch_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/cutout_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/decode_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/equalize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/gaussian_blur_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/hwc_to_chw_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/invert_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/mixup_batch_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/normalize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/normalize_pad_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/pad_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_affine_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_color_adjust_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_color_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_crop_decode_resize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_crop_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_horizontal_flip_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_horizontal_flip_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_posterize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resized_crop_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resized_crop_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_resize_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_rotation_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_select_subpolicy_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_sharpness_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_solarize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_vertical_flip_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/random_vertical_flip_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rescale_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/resize_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/resize_preserve_ar_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/resize_with_bbox_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rgba_to_bgr_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rgba_to_rgb_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rgb_to_gray_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/rotate_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/swap_red_blue_ir.cc
        ${MINDDATA_DIR}/kernels/ir/vision/uniform_aug_ir.cc
        )

    target_link_libraries(minddata-lite
        securec
        jpeg-turbo
        jpeg
        mindspore::json
        )

    # ref: https://github.com/android/ndk/issues/1202
    if(PLATFORM_ARM32)
        file(GLOB_RECURSE LIBCLANG_RT_LIB $ENV{ANDROID_NDK}/libclang_rt.builtins-arm-android.a)
        if(LIBCLANG_RT_LIB STREQUAL "")
            MESSAGE(FATAL_ERROR "Cannot find libclang_rt.builtins-arm-androi2d.a in $ENV{ANDROID_NDK}")
        endif()
        target_link_libraries(minddata-lite ${LIBCLANG_RT_LIB})
    endif()
elseif(MSLITE_MINDDATA_IMPLEMENT STREQUAL "lite_cv")
    include_directories(${MINDDATA_DIR}/kernels/image)
    message(STATUS ${MINDDATA_DIR}/kernels/image)
    add_library(minddata-lite SHARED
        ${MINDDATA_KERNELS_IMAGE_LITE_CV_FILES}
        )

    # ref: https://github.com/android/ndk/issues/1202
    if(PLATFORM_ARM32)
        file(GLOB_RECURSE LIBCLANG_RT_LIB $ENV{ANDROID_NDK}/libclang_rt.builtins-arm-android.a)
        if(LIBCLANG_RT_LIB STREQUAL "")
            MESSAGE(FATAL_ERROR "Cannot find libclang_rt.builtins-arm-androi2d.a in $ENV{ANDROID_NDK}")
        endif()
        target_link_libraries(minddata-lite ${LIBCLANG_RT_LIB})
    endif()
else()
    MESSAGE(FATAL_ERROR "MSLITE_MINDDATA_IMPLEMENT is not in [full / lite_cv / wrapper]")
endif()
