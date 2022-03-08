#!/bin/bash
python --version
which python
nrows=50000

date=$(date '+%Y-%m-%d')
ofile_dir="$HOME/logs/${date}"
mkdir -p ${ofile_dir}
ofile_prefix="${ofile_dir}/run-${nrows}rows"

ofile=${ofile_prefix}.pd
python ./test_selproj.py --mode pd --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.st.part1
python ./test_selproj.py --mode ms --partitions 1 --parallelism st --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.lazy.st.part1
python ./test_selproj.py --mode ms --lazy_mode --partitions 1 --parallelism st --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.lazy.st.part16
python ./test_selproj.py --mode ms --lazy_mode --partitions 16 --parallelism st --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.lazy.mt.part16
python ./test_selproj.py --mode ms --lazy_mode --partitions 16 --parallelism mt --rows $nrows --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

