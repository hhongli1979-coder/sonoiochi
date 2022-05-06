#!/bin/bash
python --version
which python

date=$(date '+%Y-%m-%d')
ofile_dir="$HOME/logs/${date}"
mkdir -p ${ofile_dir}
ofile_prefix="${ofile_dir}/run-"

nrows=1000000
ofile=${ofile_prefix}${nrows}.pd
python ./test_sel_over_gb.py --mode pd --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}${nrows}.ms.st.part1
python ./test_sel_over_gb.py --mode ms --partitions 1 --parallelism st --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}${nrows}.ms.lazy.st.part1
python ./test_sel_over_gb.py --mode ms --lazy_mode --partitions 1 --parallelism st --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

# ofile=${ofile_prefix}${nrows}.ms.lazy.st.part16
# python ./test_sel_over_gb.py --mode ms --lazy_mode --partitions 16 --parallelism st --rows $nrows --profiling > ${ofile} 2>&1
# grep "^###" ${ofile} > ${ofile}.summary
# awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

# ofile=${ofile_prefix}${nrows}.ms.lazy.mt.part16
# python ./test_sel_over_gb.py --mode ms --lazy_mode --partitions 16 --parallelism mt --rows $nrows --profiling > ${ofile} 2>&1
# grep "^###" ${ofile} > ${ofile}.summary
# awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

