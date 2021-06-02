#!/bin/bash
SERVER_ID=$1
sh run_distribute_train_32p.sh /disk0/zjc/dataset/preprocessed/train.mindrecord /disk0/zjc/cpm_ckpt_ms/cpm_mindspore_1p_fp32.ckpt /disk0/zjc/CPM_master/CPM/rank_table_32p.json $SERVER_ID
