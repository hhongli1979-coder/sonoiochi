#!/bin/bash

PY=/usr/bin/python3.7

export PYTHONPATH=${PYTHONPATH}:.

annotations_json=$1
det_result_json=$2
output_path_name=$3

${PY} generate_map_report.py \
--annotations_json=${annotations_json} \
--det_result_json=${det_result_json} \
--output_path_name=${output_path_name} \
--anno_type=bbox