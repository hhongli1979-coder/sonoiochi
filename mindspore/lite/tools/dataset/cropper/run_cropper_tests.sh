#!/bin/bash

unset MINDSPORE_PATH
unset LD_LIBRARY_PATH

TESTS_PATH="test_files"
BASE_TEST_FILE="testresize.cpp"
ROOT_MS_PATH="/home/mohammad/mindspore/"
CORRECT_MS_PATH="${ROOT_MS_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference/"
REMOVE_TEMP_FILES="rm -rf a.out tmp/"


# generate data for testing
GET_JSON_PATH="data/dataset/testAlbum/gen_json.py"
python ${GET_JSON_PATH}



print_start()
{
  echo -e "\e[35m\n>>>>>>    Testing: ${1}\e[0m"
}

print_error()
{
  echo "${2}"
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

# this is not part of cropper's responsibility (but needed for testing
build_executable_old()
{
  MINDSPORE_PATH="${1}"
  USER_CODES="${2}"
  echo "$1"
  echo "$2"
  g++ -I ${MINDSPORE_PATH} -I ${MINDSPORE_PATH}/include -I ${MINDSPORE_PATH}/mindspore/ccsrc/ -I ${MINDSPORE_PATH}/mindspore/ccsrc/minddata/dataset/  $USER_CODES -Wl,--allow-shlib-undefined -pthread -std=c++17 -L${MINDSPORE_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference/lib/ -lminddata-lite
}

build_executable_cropped()
{
  MINDSPORE_PATH="${1}"
  USER_CODES="${2}"
  echo "$1"
  g++ -I ${MINDSPORE_PATH} -I ${MINDSPORE_PATH}/include -I ${MINDSPORE_PATH}/mindspore/ccsrc/ -I ${MINDSPORE_PATH}/mindspore/ccsrc/minddata/dataset/  $USER_CODES -Wl,--allow-shlib-undefined -pthread -std=c++17 -L. -lminddata-lite_min
}

build_executable_not_dependent()
{
  MINDSPORE_PATH="${1}"
  USER_CODES="${2}"
  g++ $USER_CODES -Wl,--allow-shlib-undefined -pthread -std=c++17
}

run_executable_old()
{
  unset LD_LIBRARY_PATH
  export LD_LIBRARY_PATH="${ROOT_MS_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference/lib/"
  echo "${LD_LIBRARY_PATH}"
  ./a.out
}

run_executable_cropped()
{
  unset LD_LIBRARY_PATH
  LD_LIBRARY_PATH="${ROOT_MS_PATH}/mindspore/lite/tools/dataset/cropper/"
  ./a.out
}

#####################################################

g0_crop_correct_one_file()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  #####
  command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/testresize.cpp"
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

  #####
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

  #####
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

  #####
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

  #####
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

  #####
  command="crop.sh -p ${ROOT_MS_PATH}/mindspore/ccsrc/minddata/dataset/engine/ir ${TESTS_PATH}/testresize.cpp"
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

  #####
  command="crop.sh ${TESTS_PATH}/testresize.cpp -p ${ROOT_MS_PATH}/mindspore/ccsrc/minddata/dataset/engine/ir"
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

  #####
  command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/testresize.cpp ${TESTS_PATH}/alaki.cc"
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

  #####
  command="crop.sh -p ${ROOT_MS_PATH}/ ${TESTS_PATH}/testresize.cpp"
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

  #####
  command="crop.sh -p ../../../../ ${TESTS_PATH}/testresize.cpp"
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

  #####
  command="crop.sh -p ${ROOT_MS_PATH}/output/mindspore-lite-1.2.0-inference-linux-x64/inference ${TESTS_PATH}/testresize.cpp"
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

  #####
  command="crop.sh -p ../../../../../output/mindspore-lite-1.2.0-inference-linux-x64/inference ${TESTS_PATH}/testresize.cpp"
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

f1_vision_one_op()
{
  $REMOVE_TEMP_FILES
  print_start "${FUNCNAME[0]}"

  #####
  user_filename="testresize.cpp"
  command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/${user_filename} && build_executable_old ${CORRECT_MS_PATH} ${TESTS_PATH}/${user_file_name} && ./a.out"
  print_command "${command}"

  if [ "${print_output}" = true ] ; then
    bash ${command}
  else
    output=$(bash ${command} > /dev/null)
  fi

  if [ $? -ne 0 ]; then
    print_error "${FUNCNAME[0]}" "${output}"
  else
    print_success "${FUNCNAME[0]}"
  fi

}
# decide if the output of a command should be printed or not
print_output=false
print_output_if_error=true

echo "Starting TESTS"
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

$REMOVE_TEMP_FILES
simple_correct_command="crop.sh -p ${CORRECT_MS_PATH} ${TESTS_PATH}/${BASE_TEST_FILE}"
BASE_EXPECTED_OUTPUT=$( build_executable_old "${CORRECT_MS_PATH}" "${TESTS_PATH}/${BASE_TEST_FILE}" && run_executable_old)
echo "${BASE_EXPECTED_OUTPUT}"
# for all tests, there should be no stderr.
#f0_

###
# - change error message of mindspore environment variable.[47]
# - when order of commands is wrong, what to do?
# - multiple files is not working! --> add a space when iterating on args in crop.sh[58]
# -