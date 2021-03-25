echo "=============================================================================================================="
echo "Please run the train as: "
echo "python train.py device_id model max_epoch dataroot outputs_dir  "
echo "for example: python train.py --device_id 7 --model ResNet --max_epoch 200 --dataroot ./data/horse2zebra/ --outputs_dir ./outputs"
echo "================================================================================================================="

python train.py --device_id 7 --model ResNet --max_epoch 200 --dataroot ./data/horse2zebra/ --outputs_dir ./outputs
 
