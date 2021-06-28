echo "========================="
echo "runing infer ---"

cd /root/xidian_wks/lhh/ATAE_LSTM/

python eval_atae_lstm.py > /root/xidian_wks/lhh/ATAE_LSTM/scripts/test/infer_log.log 2>&1 &
