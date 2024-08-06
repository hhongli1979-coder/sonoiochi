#!/bin/bash

if [ $# -lt 1 ]; then
  echo "Usage: $0 st_log_file"
  exit
fi

LOG_FILE=$1

case_file=__case_file_temp__
stat_file=__stat_file_temp__

sed -n '/Start Run Case/,/End Run Case/p' ${LOG_FILE} | sed -n 's#.*Z\] \(test_[^ ]\+\)[[:space:]]\+ASCEND_ARM_EULEROS(\([0-9]P\))[[:space:]]\+.*3[0-9]m\([OKFail]\+\).*[[:space:]]\+[0-9.]\+s[[:space:]]\+\([^ ]\+\).*#\4/\1,\2,\3#p' > ${case_file}
sed -n '/Start Run Case/,/End Run Case/p' ${LOG_FILE} | grep -E 'Total Tests:|Total Failures:|Total Success:' | awk -F ']' '{ print $2 }' > ${stat_file}

CURRENT_PATH=`pwd`
SCRIPTS_PATH=`cd $(dirname $0); pwd`

cd $CURRENT_PATH
rm -rf logs
mkdir logs

python3 run_st.py --case_file ${case_file} --case_root=${SCRIPTS_PATH}/.. --log_path=${CURRENT_PATH}/logs

rm -rf ${case_file} ${stat_file}
