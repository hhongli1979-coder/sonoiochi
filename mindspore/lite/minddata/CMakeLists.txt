find_package(Patch)
if(NOT Patch_FOUND)
  message(FATAL_ERROR "Patch not found, please set environment variable MS_PATCH_PATH to path where Patch is located, "
  "usually found in GIT_PATH/usr/bin on Windows")
endif()

include(${TOP_DIR}/cmake/external_libs/jpeg_turbo.cmake)
include(${TOP_DIR}/cmake/external_libs/zlib.cmake)

set(MINDDATA_DIR ${CCSRC_DIR}/minddata/dataset)
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CXX_FLAGS_DEBUG "$ENV{CXXFLAGS} -O0 -g2 -ggdb -fno-inline-functions -fno-omit-frame-pointer \
  -D_LIBCPP_INLINE_VISIBILITY='' -D_LIBCPP_DISABLE_EXTERN_TEMPLATE=1 -DHALF_ENABLE_CPP11_USER_LITERALS=0 \
  -D_FORTIFY_SOURCE=2 -Wno-cpp")
if(TARGET_AOS_ARM)
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -Wno-sign-compare -Wno-overloaded-virtual \
        -Wno-unused-variable")
    set(CMAKE_CXX_FLAGS "$ENV{CXXFLAGS} -std=c++17 -Wall -fPIC -march=armv8.2-a -funsafe-math-optimizations \
        -ftree-vectorize -flax-vector-conversions")
else()
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -Werror -Wno-return-std-move -Wno-unused-private-field \
      -Wno-unused-lambda-capture -Wno-sign-compare -Wno-overloaded-virtual -Wno-unneeded-internal-declaration \
      -Wno-unused-variable -Wno-pessimizing-move -Wno-inconsistent-missing-override")
    set(CMAKE_CXX_FLAGS "$ENV{CXXFLAGS} -I/usr/local/include -std=c++17 -Wall -fPIC")
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OPTION_CXX_FLAGS}")

if(PLATFORM_ARM)
    if(TARGET_AOS_ARM)
        set(CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -O2 -Wno-sign-compare -Wno-overloaded-virtual \
          -Wno-unused-variable -DHALF_ENABLE_CPP11_USER_LITERALS=0 -D_FORTIFY_SOURCE=2 -O2")
    else()
        set(CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -O2 -Werror -Wno-return-std-move -Wno-unused-private-field \
          -Wno-unused-lambda-capture -Wno-sign-compare -Wno-overloaded-virtual -Wno-unneeded-internal-declaration \
          -Wno-unused-variable -Wno-pessimizing-move -Wno-inconsistent-missing-override \
          -DHALF_ENABLE_CPP11_USER_LITERALS=0 -D_FORTIFY_SOURCE=2")
    endif()
else()
    set(CMAKE_CXX_FLAGS_RELEASE "$ENV{CXXFLAGS} -O2 -Wl,--allow-shlib-undefined -DHALF_ENABLE_CPP11_USER_LITERALS=0 \
      -D_FORTIFY_SOURCE=2")
endif()
if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
    # debug mode do not change flags
else()
    set(CMAKE_C_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong -Wno-attributes \
      -Wno-deprecated-declarations -Wno-missing-braces ${CMAKE_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong -Wno-attributes \
      -Wno-deprecated-declarations -Wno-missing-braces -Wno-overloaded-virtual ${CMAKE_CXX_FLAGS}")
    if(TARGET_AOS_ARM)
        set(CMAKE_C_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -fstack-protector-strong -Wno-attributes \
        -Wno-deprecated-declarations -Wno-missing-braces ${CMAKE_C_FLAGS}")
        set(CMAKE_CXX_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -fstack-protector-strong -Wno-attributes \
        -Wno-deprecated-declarations -Wno-missing-braces -Wno-overloaded-virtual ${CMAKE_CXX_FLAGS}")
    else()
        set(CMAKE_C_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong -Wno-attributes \
        -Wno-deprecated-declarations -Wno-missing-braces ${CMAKE_C_FLAGS}")
        set(CMAKE_CXX_FLAGS "-fPIC -fPIE -D_FORTIFY_SOURCE=2 -O2 -Wall -Werror -fstack-protector-strong \
        -Wno-attributes -Wno-deprecated-declarations -Wno-missing-braces -Wno-overloaded-virtual ${CMAKE_CXX_FLAGS}")
    endif()
endif()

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

if(MSLITE_ENABLE_RUNTIME_GLOG AND (MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE))
    add_definitions(-DUSE_GLOG)
    string(REPLACE "-fno-rtti" "" CMAKE_C_FLAGS ${CMAKE_C_FLAGS})
    string(REPLACE "-fno-rtti" "" CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS})
endif()

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/api MINDDATA_API_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/callback MINDDATA_CALLBACK_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/core MINDDATA_CORE_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine MINDDATA_ENGINE_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/consumers MINDDATA_ENGINE_CONSUMERS_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops MINDDATA_ENGINE_DATASETOPS_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops/map_op MINDDATA_ENGINE_DATASETOPS_MAPOP_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops/source MINDDATA_ENGINE_DATASETOPS_SOURCE_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/datasetops/source/sampler
  MINDDATA_ENGINE_DATASETOPS_SOURCE_SAMPLER_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/ir/datasetops MINDDATA_ENGINE_IR_DATASETOPS_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/ir/datasetops/source MINDDATA_ENGINE_IR_DATASETOPS_SOURCE_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt MINDDATA_ENGINE_OPT_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt/post MINDDATA_ENGINE_OPT_POST_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt/pre MINDDATA_ENGINE_OPT_PRE_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/opt/util MINDDATA_ENGINE_OPT_UTIL_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/engine/perf MINDDATA_ENGINE_PERF_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels MINDDATA_KERNELS_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/image MINDDATA_KERNELS_IMAGE_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/data MINDDATA_KERNELS_DATA_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/util MINDDATA_UTIL_SRC_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/image/lite_cv  MINDDATA_KERNELS_IMAGE_LITE_CV_FILES)

AUX_SOURCE_DIRECTORY(${MINDDATA_DIR}/kernels/ir MINDDATA_KERNELS_IR_SRC_FILES)

message(STATUS "Compile minddata in [${MSLITE_MINDDATA_IMPLEMENT}] mode")
if(MSLITE_MINDDATA_IMPLEMENT STREQUAL "full")
    if(MSLITE_ENABLE_ACL)
        include_directories(${CCSRC_DIR})
    endif()

    include_directories("${MINDDATA_DIR}")
    include_directories("${MINDDATA_DIR}/kernels/image")
    include_directories("${MINDDATA_DIR}/liteapi")
    include_directories("${TOP_DIR}")
    include_directories("${TOP_DIR}/mindspore/ops/kernel/cpu")

    set(MINDDATA_FULL_SRC
        ${TOP_DIR}/mindspore/lite/src/litert/cxx_api/types.cc
        ${TOP_DIR}/mindspore/lite/src/litert/cxx_api/tensor_utils.cc
        ${TOP_DIR}/mindspore/lite/src/litert/cxx_api/tensor/tensor_impl.cc
        ${TOP_DIR}/mindspore/lite/src/tensor.cc
        ${TOP_DIR}/mindspore/ops/kernel/cpu/nnacl/tensor_c_utils.c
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
        ${MINDDATA_DIR}/engine/datasetops/data_queue_op.cc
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
        ${MINDDATA_DIR}/engine/opt/pre/debug_mode_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/deep_copy_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/epoch_ctrl_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/getter_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/input_validation_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/insert_map_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/node_removal_pass.cc
        ${MINDDATA_DIR}/engine/opt/pre/skip_pushdown_pass.cc
        ${MINDDATA_DIR}/engine/opt/post/auto_worker_pass.cc
        ${MINDDATA_DIR}/engine/opt/pass.cc
        ${MINDDATA_DIR}/engine/perf/auto_tune.cc
        ${MINDDATA_DIR}/engine/perf/connector_size.cc
        ${MINDDATA_DIR}/engine/perf/dataset_iterator_tracing.cc
        ${MINDDATA_DIR}/engine/perf/device_queue_tracing.cc
        ${MINDDATA_DIR}/engine/perf/info_collector.cc
        ${MINDDATA_DIR}/engine/perf/monitor.cc
        ${MINDDATA_DIR}/engine/perf/profiling.cc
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

        if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
            set(MINDDATA_FULL_SRC
                ${MINDDATA_FULL_SRC}
                ${MINDDATA_DIR}/kernels/image/pad_op.cc
                ${MINDDATA_DIR}/kernels/ir/vision/pad_ir.cc
                ${MINDDATA_DIR}/kernels/image/swap_red_blue_op.cc
                ${MINDDATA_DIR}/kernels/ir/vision/swap_red_blue_ir.cc
                ${MINDDATA_DIR}/kernels/image/rescale_op.cc
                ${MINDDATA_DIR}/kernels/ir/vision/rescale_ir.cc
                ${MINDDATA_DIR}/core/cv_tensor.cc
                ${MINDDATA_DIR}/kernels/image/resize_cubic_op.cc
                )

            if(MSLITE_ENABLE_ACL)
                add_definitions(-DENABLE_DVPP)
                set(MINDDATA_FULL_SRC
                    ${MINDDATA_FULL_SRC}
                    ${MINDDATA_DIR}/core/device_tensor.cc
                    ${MINDDATA_DIR}/kernels/ir/vision/ascend_vision_ir.cc)
                add_subdirectory(${MINDDATA_DIR}/kernels/image/dvpp kernels-dvpp-image)
            endif()

        endif()

    add_library(minddata-lite-obj OBJECT
            ${MINDDATA_KERNELS_IMAGE_LITE_CV_FILES}
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/log.cc
            ${CORE_DIR}/utils/ms_utils.cc
            ${MINDDATA_FULL_SRC}
            )
    add_dependencies(minddata-lite-obj fbs_src)
    set(minddata_lite_submodules
        $<TARGET_OBJECTS:minddata-lite-obj>
    )
    if((MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE) AND MSLITE_ENABLE_ACL)
        add_dependencies(minddata-lite-obj kernels-dvpp-image)
        set(minddata_lite_submodules
            ${minddata_lite_submodules}
            $<TARGET_OBJECTS:kernels-dvpp-image>
        )
    endif()

    add_library(minddata-lite SHARED ${minddata_lite_submodules})
    add_library(minddata-lite_static STATIC ${minddata_lite_submodules})
    set_target_properties(minddata-lite_static PROPERTIES OUTPUT_NAME "minddata-lite")

    if(TARGET_AOS_ARM)
        set(THREADS_PREFER_PTHREAD_FLAG ON)
        target_link_libraries(minddata-lite
                securec
                mindspore::jpeg_turbo
                mindspore::turbojpeg
                mindspore::json
                pthread
                )
        target_link_libraries(minddata-lite_static
                securec
                mindspore::jpeg_turbo
                mindspore::turbojpeg
                mindspore::json
                pthread
                )
    else()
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
    endif()

    if((MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE) AND MSLITE_ENABLE_ACL)
        target_link_libraries(minddata-lite
            mindspore_core
            mindspore_ops
            mindspore::opencv_core
            mindspore::opencv_imgcodecs
            mindspore::opencv_imgproc
            )
        target_link_libraries(minddata-lite_static
            mindspore_core
            mindspore_ops
            mindspore::opencv_core
            mindspore::opencv_imgcodecs
            mindspore::opencv_imgproc
            )
    endif()

    # ref: https://github.com/android/ndk/issues/1202
    if(ANDROID_NDK)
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
    endif()
elseif(MSLITE_MINDDATA_IMPLEMENT STREQUAL "wrapper")
    if(MSLITE_ENABLE_ACL)
        include_directories(${CCSRC_DIR})
    endif()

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
            ${CMAKE_CURRENT_SOURCE_DIR}/../src/litert/cxx_api/types.cc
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
    endif()

    if(PLATFORM_ARM32 OR PLATFORM_ARM64)
        target_link_libraries(minddata-lite log)
    endif()
elseif(MSLITE_MINDDATA_IMPLEMENT STREQUAL "lite")
    include_directories(./)

    set(MINDDATA_API_SRC_FILES
        dataset/api/execute.cc
        dataset/api/transforms.cc)

    set(MINDDATA_UTIL_SRC_FILES
        dataset/util/memory_pool.cc
        dataset/util/path.cc
        dataset/util/status.cc)

    set(MINDDATA_CORE_SRC_FILES
        dataset/core/ascend_resource.cc
        dataset/core/config_manager.cc
        dataset/core/data_type.cc
        dataset/core/de_tensor.cc
        dataset/core/device_resource.cc
        dataset/core/device_tensor.cc
        dataset/core/global_context.cc
        dataset/core/tensor.cc
        dataset/core/tensor_helpers.cc
        dataset/core/tensor_row.cc
        dataset/core/tensor_shape.cc
        dataset/core/types.cc)

    set(MINDDATA_KERNELS_SRC_FILES
        dataset/kernels/c_func_op.cc
        dataset/kernels/tensor_op.cc)

    set(MINDDATA_KERNELS_IMAGE_SRC_FILES
        dataset/kernels/image/adjust_brightness_op.cc
        dataset/kernels/image/adjust_contrast_op.cc
        dataset/kernels/image/adjust_gamma_op.cc
        dataset/kernels/image/adjust_hue_op.cc
        dataset/kernels/image/adjust_saturation_op.cc
        dataset/kernels/image/auto_augment_op.cc
        dataset/kernels/image/convert_color_op.cc
        dataset/kernels/image/crop_op.cc
        dataset/kernels/image/decode_op.cc
        dataset/kernels/image/decode_video_op.cc
        dataset/kernels/image/erase_op.cc
        dataset/kernels/image/exif_utils.cc
        dataset/kernels/image/gaussian_blur_op.cc
        dataset/kernels/image/horizontal_flip_op.cc
        dataset/kernels/image/lite_image_utils.cc
        dataset/kernels/image/math_utils.cc
        dataset/kernels/image/normalize_op.cc
        dataset/kernels/image/normalize_pad_op.cc
        dataset/kernels/image/pad_to_size_op.cc
        dataset/kernels/image/perspective_op.cc
        dataset/kernels/image/rand_augment_op.cc
        dataset/kernels/image/random_adjust_sharpness_op.cc
        dataset/kernels/image/random_auto_contrast_op.cc
        dataset/kernels/image/random_equalize_op.cc
        dataset/kernels/image/random_invert_op.cc
        dataset/kernels/image/random_lighting_op.cc
        dataset/kernels/image/resize_cubic_op.cc
        dataset/kernels/image/resize_op.cc
        dataset/kernels/image/resized_crop_op.cc
        dataset/kernels/image/rgb_to_bgr_op.cc
        dataset/kernels/image/rotate_op.cc
        dataset/kernels/image/slice_patches_op.cc
        dataset/kernels/image/to_tensor_op.cc
        dataset/kernels/image/trivial_augment_wide_op.cc
        dataset/kernels/image/vertical_flip_op.cc
        dataset/kernels/image/video_utils.cc)

    set(MINDDATA_KERNELS_IMAGE_LITE_CV_SRC_FILES
        dataset/kernels/image/lite_cv/canny.cc
        dataset/kernels/image/lite_cv/gaussian_blur.cc
        dataset/kernels/image/lite_cv/image_process.cc
        dataset/kernels/image/lite_cv/lite_mat.cc
        dataset/kernels/image/lite_cv/warp_affine.cc)

    set(MINDDATA_KERNELS_DATA_SRC_FILES
        dataet/kernels/data/compose_op.cc
        dataet/kernels/data/concatenate_op.cc
        dataet/kernels/data/data_utils.cc
        dataet/kernels/data/duplicate_op.cc
        dataet/kernels/data/fill_op.cc
        dataet/kernels/data/mask_op.cc
        dataet/kernels/data/one_hot_op.cc
        dataet/kernels/data/pad_end_op.cc
        dataet/kernels/data/parse_example_op.cc
        dataet/kernels/data/random_apply_op.cc
        dataet/kernels/data/random_choice_op.cc
        dataet/kernels/data/slice_op.cc
        dataet/kernels/data/to_float16_op.cc
        dataet/kernels/data/type_cast_op.cc
        dataet/kernels/data/unique_op.cc)

    set({MINDDATA_KERNELS_IR_SRC_FILES
        dataset/kernels/ir/validators.cc)

    set(MINDDATA_KERNELS_IR_DATA_SRC_FILES
        dataset/kernels/ir/data/transforms_ir.cc)

    set(MINDDATA_KERNELS_IR_VISION_SRC_FILES
        dataset/kernels/ir/vision/affine_ir.cc
        dataset/kernels/ir/vision/auto_contrast_ir.cc
        dataset/kernels/ir/vision/bounding_box_augment_ir.cc
        dataset/kernels/ir/vision/center_crop_ir.cc
        dataset/kernels/ir/vision/crop_ir.cc
        dataset/kernels/ir/vision/cutmix_batch_ir.cc
        dataset/kernels/ir/vision/cutout_ir.cc
        dataset/kernels/ir/vision/decode_ir.cc
        dataset/kernels/ir/vision/equalize_ir.cc
        dataset/kernels/ir/vision/gaussian_blur_ir.cc
        dataset/kernels/ir/vision/hwc_to_chw_ir.cc
        dataset/kernels/ir/vision/invert_ir.cc
        dataset/kernels/ir/vision/mixup_batch_ir.cc
        dataset/kernels/ir/vision/normalize_ir.cc
        dataset/kernels/ir/vision/normalize_pad_ir.cc
        dataset/kernels/ir/vision/pad_ir.cc
        dataset/kernels/ir/vision/random_affine_ir.cc
        dataset/kernels/ir/vision/random_color_adjust_ir.cc
        dataset/kernels/ir/vision/random_color_ir.cc
        dataset/kernels/ir/vision/random_crop_decode_resize_ir.cc
        dataset/kernels/ir/vision/random_crop_ir.cc
        dataset/kernels/ir/vision/random_crop_with_bbox_ir.cc
        dataset/kernels/ir/vision/random_horizontal_flip_ir.cc
        dataset/kernels/ir/vision/random_horizontal_flip_with_bbox_ir.cc
        dataset/kernels/ir/vision/random_posterize_ir.cc
        dataset/kernels/ir/vision/random_resized_crop_ir.cc
        dataset/kernels/ir/vision/random_resized_crop_with_bbox_ir.cc
        dataset/kernels/ir/vision/random_resize_ir.cc
        dataset/kernels/ir/vision/random_resize_with_bbox_ir.cc
        dataset/kernels/ir/vision/random_rotation_ir.cc
        dataset/kernels/ir/vision/random_select_subpolicy_ir.cc
        dataset/kernels/ir/vision/random_sharpness_ir.cc
        dataset/kernels/ir/vision/random_solarize_ir.cc
        dataset/kernels/ir/vision/random_vertical_flip_ir.cc
        dataset/kernels/ir/vision/random_vertical_flip_with_bbox_ir.cc
        dataset/kernels/ir/vision/rescale_ir.cc
        dataset/kernels/ir/vision/resize_ir.cc
        dataset/kernels/ir/vision/resize_preserve_ar_ir.cc
        dataset/kernels/ir/vision/resize_with_bbox_ir.cc
        dataset/kernels/ir/vision/rgba_to_bgr_ir.cc
        dataset/kernels/ir/vision/rgba_to_rgb_ir.cc
        dataset/kernels/ir/vision/rgb_to_gray_ir.cc
        dataset/kernels/ir/vision/rotate_ir.cc
        dataset/kernels/ir/vision/swap_red_blue_ir.cc
        dataset/kernels/ir/vision/uniform_aug_ir.cc)

    add_library(minddata-lite SHARED
        ${MINDDATA_API_SRC_FILES}
        ${MINDDATA_UTIL_SRC_FILES}
        ${MINDDATA_CORE_SRC_FILES}
        ${MINDDATA_KERNELS_SRC_FILES}
        ${MINDDATA_KERNELS_DATA_SRC_FILES}
        ${MINDDATA_KERNELS_IMAGE_SRC_FILES}
        ${MINDDATA_KERNELS_IMAGE_LITE_CV_SRC_FILES}
        ${MINDDATA_KERNELS_IR_SRC_FILES}
        ${MINDDATA_KERNELS_IR_DATA_SRC_FILES}
        ${MINDDATA_KERNELS_IR_VISION_SRC_FILES}
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/common/log.cc
        ${CORE_DIR}/utils/ms_utils.cc)

    target_link_libraries(minddata-lite
        securec
        jpeg-turbo
        jpeg
        mindspore::json)

    # ref: https://github.com/android/ndk/issues/1202
    if(PLATFORM_ARM32)
        file(GLOB_RECURSE LIBCLANG_RT_LIB $ENV{ANDROID_NDK}/libclang_rt.builtins-arm-android.a)
        if(LIBCLANG_RT_LIB STREQUAL "")
            MESSAGE(FATAL_ERROR "Cannot find libclang_rt.builtins-arm-androi2d.a in $ENV{ANDROID_NDK}")
        endif()
        target_link_libraries(minddata-lite ${LIBCLANG_RT_LIB})
    endif()
elseif(MSLITE_MINDDATA_IMPLEMENT STREQUAL "lite_cv")
    if(MSLITE_ENABLE_ACL)
        include_directories(${CCSRC_DIR})
    endif()

    include_directories(dataset/kernels/image)

    set(MINDDATA_KERNELS_IMAGE_LITE_CV_SRC_FILES
        dataset/kernels/image/lite_cv/canny.cc
        dataset/kernels/image/lite_cv/gaussian_blur.cc
        dataset/kernels/image/lite_cv/image_process.cc
        dataset/kernels/image/lite_cv/lite_mat.cc
        dataset/kernels/image/lite_cv/warp_affine.cc)

    add_library(minddata-lite SHARED
        ${MINDDATA_KERNELS_IMAGE_LITE_CV_SRC_FILES})

    # ref: https://github.com/android/ndk/issues/1202
    if(PLATFORM_ARM32)
        file(GLOB_RECURSE LIBCLANG_RT_LIB $ENV{ANDROID_NDK}/libclang_rt.builtins-arm-android.a)
        if(LIBCLANG_RT_LIB STREQUAL "")
            MESSAGE(FATAL_ERROR "Cannot find libclang_rt.builtins-arm-androi2d.a in $ENV{ANDROID_NDK}")
        endif()
        target_link_libraries(minddata-lite ${LIBCLANG_RT_LIB})
    endif()
endif()

if(MSLITE_ENABLE_CLOUD_FUSION_INFERENCE OR MSLITE_ENABLE_CLOUD_INFERENCE)
    target_link_libraries(minddata-lite ${PYTHON_LIBRARIES})
endif()
