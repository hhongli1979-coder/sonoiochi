#!/bin/bash


sh run_test_distribute_ascend.sh /disk0/zjc/dataset/finetune_0525/finetune_dev.mindrecord /disk0/zjc/dataset/finetune_0525/dev.json /disk0/zjc/dataset/finetune_0525/finetune_test.mindrecord /disk0/zjc/dataset/finetune_0525/test.json /disk2/ckpt_33_dev 8 /disk0/zjc/rank_table_2p.json
