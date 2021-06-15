#!/bin/bash


sh run_zero-shot_inference_distribute_ascend.sh /disk0/zjc/dataset/zero_shot_dataset_infer/test.mindrecord /disk0/zjc/dataset/zero_shot_dataset_infer/true_labels.txt /disk0/zjc/cpm_ckpt_ms/cpm_mindspore_1p_fp32.ckpt /disk0/zjc/rank_table_2p.json
