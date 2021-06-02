#!/bin/bash
sh run_distribute_train_8p.sh /disk0/zjc/dataset/preprocessed/train.mindrecord /disk0/zjc/cpm_ckpt_ms/cpm_mindspore_1p_fp32.ckpt /disk0/zjc/rank_table_8p.json
