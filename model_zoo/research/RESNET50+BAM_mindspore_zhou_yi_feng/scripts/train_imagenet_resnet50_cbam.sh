python train_imagenet.py \
            --amp_level O0 \
            --arch resnet \
            --depth 50 \
            --epochs 100 \
            --batch_size 32 \
            --lr 0.1 \
            --att-type CBAM \
            --prefix RESNET50_IMAGENET_CBAM \
            --data ../imagenet_demo
