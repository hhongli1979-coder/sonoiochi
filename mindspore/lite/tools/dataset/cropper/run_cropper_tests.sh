#!/bin/bash

TESTS_PATH="test_files"
BASE_TEST_FILE="testresize.cpp"
ROOT_MS_PATH="/home/mohammad/mindspore/"
CORRECT_MS_PATH="${ROOT_MS_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference/"
EXT_DEP_PATH="${ROOT_MS_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference/third_party/libjpeg-turbo/lib/"

unset MINDSPORE_PATH
unset LD_LIBRARY_PATH

REMOVE_TEMP_FILES="rm -rf a.out tmp/ libminddata-lite_min.so"


# generate data for testing
GET_JSON_PATH="data/dataset/testAlbum/gen_json.py"
python ${GET_JSON_PATH}


print_start()
{
  echo -e "\e[35m\n>>>>>>    Testing: ${1}\e[0m"
}

# $1: place of the error
# $2: stdout/stderr of the run (error content)
print_error()
{
  if [ "${print_output_if_error}" = true ]; then
    echo -e "${2}"
  fi
  echo -e "\e[31m>>>>>>    FAILED: ${1}.\e[0m"
}

print_success()
{
  echo -e "\e[32m>>>>>>    PASS: ${1}.\e[0m"
}

print_command()
{
  echo -e ">>>>>>    COMMAND: ${1}"
}

# use the original libminddata-lite as the MD library
build_executable_old()
{
  MINDSPORE_PATH="${1}"
  USER_CODES="${2}"
  g++ -I ${MINDSPORE_PATH} -I ${MINDSPORE_PATH}/include -I ${MINDSPORE_PATH}/mindspore/ccsrc/ -I ${MINDSPORE_PATH}/mindspore/ccsrc/minddata/dataset/  $USER_CODES -Wl,--allow-shlib-undefined -pthread -std=c++17 -L${MINDSPORE_PATH}/lib/ -lminddata-lite
}

# use the cropped libminddata-lite as the MD library
build_executable_cropped()
{
  MINDSPORE_PATH="${1}"
  USER_CODES="${2}"
  g++ -I ${MINDSPORE_PATH} -I ${MINDSPORE_PATH}/include -I ${MINDSPORE_PATH}/mindspore/ccsrc/ -I ${MINDSPORE_PATH}/mindspore/ccsrc/minddata/dataset/  $USER_CODES -Wl,--allow-shlib-undefined -pthread -std=c++17 -L. -lminddata-lite_min
}

# In cases where code is not dependent on MD at all
build_executable_not_dependent()
{
  MINDSPORE_PATH="${1}"
  USER_CODES="${2}"
  g++ $USER_CODES -Wl,--allow-shlib-undefined -pthread -std=c++17
}

# Run the code by linking the proper library (original MD lite)
run_executable_old()
{
  unset LD_LIBRARY_PATH
  export LD_LIBRARY_PATH="${EXT_DEP_PATH}:${ROOT_MS_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference/lib/"
  ./a.out
}

# Run the code by linking the proper library (cropped MD lite)
run_executable_cropped()
{
  unset LD_LIBRARY_PATH
  export LD_LIBRARY_PATH="${EXT_DEP_PATH}:${ROOT_MS_PATH}/mindspore/lite/tools/dataset/cropper/"
  ./a.out
}

#####################################################

g0_crop_correct_one_file()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/${BASE_TEST_FILE}"
  print_command "${command}"
  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g1_crop_no_args()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh"
  print_command ${command}

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -eq 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g2_crop_path_not_set()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh ${TESTS_PATH}${BASE_TEST_FILE}"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -eq 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g3_crop_no_file()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ${CORRECT_MS_PATH}"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -eq 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g4_crop_file_wrong()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/not_exist.cpp"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -eq 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g5_crop_ms_path_wrong()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ${ROOT_MS_PATH}/mindspore/ccsrc/minddata/dataset/engine/ir ${TESTS_PATH}/${BASE_TEST_FILE}"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -eq 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g6_crop_wrong_order()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh ${TESTS_PATH}/${BASE_TEST_FILE} -p ${ROOT_MS_PATH}/mindspore/ccsrc/minddata/dataset/engine/ir"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -eq 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g7_crop_correct_multiple_files()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/${BASE_TEST_FILE} ${TESTS_PATH}/alaki.cc"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output="$(bash ${command} 2>&1)"
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g8_crop_correct_absolute_path_clone()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ${ROOT_MS_PATH}/ ${TESTS_PATH}/${BASE_TEST_FILE}"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g9_crop_correct_relative_path_clone()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ../../../../ ${TESTS_PATH}/${BASE_TEST_FILE}"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g10_crop_correct_absolute_path_tarball()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ${ROOT_MS_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference ${TESTS_PATH}/${BASE_TEST_FILE}"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

g11_crop_correct_relative_path_tarball()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  command="crop.sh -p ../../../../../output/mindspore-lite-1.2.0-inference-linux-x64/inference ${TESTS_PATH}/${BASE_TEST_FILE}"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} 2>&1)
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi
}

#############################################################3

# to see if the library is cropped as expected (code can run properly with it):
# 1. make sure libminddata-lite_min.so is created successfully.
# 2. compare the output of running the code with the cropped library against running it with original library
f1_test_file()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  filename="${1}"
  $REMOVE_TEMP_FILES
  crop_command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/${filename}"
  print_command "${crop_command}"
  if [ "${print_output}" = true ] ; then
    bash ${crop_command}
  else
    crop_output=$(bash ${crop_command} 2>&1)
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "cropping failed: --> ${crop_output}"
    return
  fi

  expected_output=$( build_executable_old "${CORRECT_MS_PATH}" "${TESTS_PATH}/${filename}" && run_executable_old)
  generated_output=$( build_executable_cropped "${CORRECT_MS_PATH}" "${TESTS_PATH}/${filename}" && run_executable_cropped)
  
  # assumes there is always something written to stdout/stderr by test file.
  if [ "$expected_output" = "$generated_output" ]; then
    if [ "${print_output}" = true ]; then
      echo "${generated_output}"
      echo "${expected_output}"
    fi
    print_success "${FUNCNAME[0]} --> ${filename}"
  else
    if [ "${print_output}" = true ] && [ "${print_output_if_error}" != true ]; then
      echo "${generated_output}"
      echo "${expected_output}"
    fi
    print_error "${FUNCNAME[0]}" "Wanted:\n${expected_output}\nGot:\n${generated_output}"
  fi

}

# decide if the output of a command should be printed or not
print_output=false
print_output_if_error=true

echo "Starting Initial TESTS"
g0_crop_correct_one_file
g1_crop_no_args
g2_crop_path_not_set
g3_crop_no_file
g4_crop_file_wrong
g5_crop_ms_path_wrong
g6_crop_wrong_order
g7_crop_correct_multiple_files
g8_crop_correct_absolute_path_clone
g9_crop_correct_relative_path_clone
g10_crop_correct_absolute_path_tarball # must be extracted beforehand
g11_crop_correct_relative_path_tarball # must be extracted beforehand


filename="${BASE_TEST_FILE}"

f1_test_file "${filename}"
