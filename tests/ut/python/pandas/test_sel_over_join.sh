#!/bin/bash
python --version
which python
nrows=1000000

date=$(date '+%Y-%m-%d')
ofile_dir="$HOME/logs/${date}"
mkdir -p ${ofile_dir}
ofile_prefix="${ofile_dir}/run-${nrows}rows"

# Filter join of 1/25 of the fact table
join_ff="join_ff-0.04"
ofile=${ofile_prefix}.pd.${join_ff}
python ./test_sel_over_join.py --mode pd --rows $nrows --join_ff 1 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.st.part1
python ./test_sel_over_join.py --mode ms --partitions 1 --parallelism st --rows $nrows --join_ff 1 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.lazy.st.part1
python ./test_sel_over_join.py --mode ms --lazy_mode --partitions 1 --parallelism st --rows $nrows --join_ff 1 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

# Filter join of 1/10 of the fact table
join_ff="join_ff-0.10"
ofile=${ofile_prefix}.pd.${join_ff}
python ./test_sel_over_join.py --mode pd --rows $nrows --join_ff 2 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.st.part1
python ./test_sel_over_join.py --mode ms --partitions 1 --parallelism st --rows $nrows --join_ff 2 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.lazy.st.part1
python ./test_sel_over_join.py --mode ms --lazy_mode --partitions 1 --parallelism st --rows $nrows --join_ff 2 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

# Look-up join
join_ff="join_ff-1.00"
ofile=${ofile_prefix}.pd.${join_ff}
python ./test_sel_over_join.py --mode pd --rows $nrows --join_ff 3 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.st.part1
python ./test_sel_over_join.py --mode ms --partitions 1 --parallelism st --rows $nrows --join_ff 3 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.lazy.st.part1
python ./test_sel_over_join.py --mode ms --lazy_mode --partitions 1 --parallelism st --rows $nrows --join_ff 3 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

# Expanding join with the expansion factor of 2
join_ff="join_ff-2.00"
ofile=${ofile_prefix}.pd.${join_ff}
python ./test_sel_over_join.py --mode pd --rows $nrows --join_ff 4 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.st.part1
python ./test_sel_over_join.py --mode ms --partitions 1 --parallelism st --rows $nrows --join_ff 4 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

ofile=${ofile_prefix}.ms.${join_ff}.lazy.st.part1
python ./test_sel_over_join.py --mode ms --lazy_mode --partitions 1 --parallelism st --rows $nrows --join_ff 4 --profiling > ${ofile} 2>&1
grep "^###" ${ofile} > ${ofile}.summary
awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

# ofile=${ofile_prefix}.ms.lazy.st.part16
# python ./test_sel_over_join.py --mode ms --lazy_mode --partitions 16 --parallelism st --rows $nrows --profiling > ${ofile} 2>&1
# grep "^###" ${ofile} > ${ofile}.summary
# awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

# ofile=${ofile_prefix}.ms.lazy.mt.part16
# python ./test_sel_over_join.py --mode ms --lazy_mode --partitions 16 --parallelism mt --rows $nrows --profiling > ${ofile} 2>&1
# grep "^###" ${ofile} > ${ofile}.summary
# awk -F "," '{ print $4 }' ${ofile}.summary > ${ofile}.run_time

