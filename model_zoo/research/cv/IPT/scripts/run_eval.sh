python ../eval.py --dir_data ../../data/ --data_test Set5 --nochange --test_only --ext img --chop_new --scale 4 --pth_path ./model/IPT_sr4.ckp
python ../eval.py --dir_data ../../data/ --data_test Set14 --nochange --test_only --ext img --chop_new --scale 4 --pth_path ./model/IPT_sr4.ckpt
python ../eval.py --dir_data ../../data/ --data_test B100 --nochange --test_only --ext img --chop_new --scale 4 --pth_path ./model/IPT_sr4.ckpt
python ../eval.py --dir_data ../../data/ --data_test Urban100 --nochange --test_only --ext img --chop_new --scale 4 --pth_path ./model/IPT_sr4.ckpt
python ../eval.py --dir_data ../../data/ --data_test Set5 --nochange --test_only --ext img --chop_new --scale 3 --pth_path ./model/IPT_sr3.ckpt
python ../eval.py --dir_data ../../data/ --data_test Set14 --nochange --test_only --ext img --chop_new --scale 3 --pth_path ./model/IPT_sr3.ckpt
python ../eval.py --dir_data ../../data/ --data_test B100 --nochange --test_only --ext img --chop_new --scale 3 --pth_path ./model/IPT_sr3.ckpt
python ../eval.py --dir_data ../../data/ --data_test Urban100 --nochange --test_only --ext img --chop_new --scale 3 --pth_path ./model/IPT_sr3.ckpt
python ../eval.py --dir_data ../../data/ --data_test Set5 --nochange --test_only --ext img --chop_new --scale 2 --pth_path ./model/IPT_sr2.ckpt
python ../eval.py --dir_data ../../data/ --data_test Set14 --nochange --test_only --ext img --chop_new --scale 2 --pth_path ./model/IPT_sr2.ckpt
python ../eval.py --dir_data ../../data/ --data_test B100 --nochange --test_only --ext img --chop_new --scale 2 --pth_path ./model/IPT_sr2.ckpt
python ../eval.py --dir_data ../../data/ --data_test Urban100 --nochange --test_only --ext img --chop_new --scale 2 --pth_path ./model/IPT_sr2.ckpt

##denoise
python ../eval.py --dir_data ../../data/ --data_test CBSD68 --nochange --test_only --ext img --chop_new --scale 1 --denoise --sigma 30 --pth_path ./model/IPT_denoise30.ckpt
python ../eval.py --dir_data ../../data/ --data_test CBSD68 --nochange --test_only --ext img --chop_new --scale 1 --denoise --sigma 50 --pth_path ./model/IPT_denoise50.ckpt
python ../eval.py --dir_data ../../data/ --data_test Urban100 --nochange --test_only --ext img --chop_new --scale 1 --denoise --sigma 30 --pth_path ./model/IPT_denoise30.ckpt
python ../eval.py --dir_data ../../data/ --data_test Urban100 --nochange --test_only --ext img --chop_new --scale 1 --denoise --sigma 50 --pth_path ./model/IPT_denoise50.ckpt

##derain
python ../eval.py --dir_data ../../data/ --data_test Rain100L --nochange --test_only --ext img --chop_new --scale 1 --derain --pth_path ./model/IPT_derain.ckpt --derain_test 1