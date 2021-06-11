from mindspore import Tensor, nn
from pix2pix_dataset import pix2pixDataset_val, create_val_dataset, create_train_dataset
from tools import save_image
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from loss import D_Loss, D_WithLossCell, G_Loss, G_WithLossCell, TrainOneStepCell
from config import get_args
from pix2pix import Pix2Pix
from pix2pix import get_generator, get_discriminator
from tools import get_lr, get_lr_new


# 思佳老师修改
if __name__ == '__main__':

    args = get_args()

    # 数据
    # dataset = pix2pixDataset(root_dir=args.train_data_dir)
    dataset_val = pix2pixDataset_val(root_dir=args.val_data_dir)
    # ds = create_train_dataset(dataset)
    ds_val = create_val_dataset(dataset_val)
    print("ds:", ds_val.get_dataset_size())
    print("ds:", ds_val.get_col_names())
    print("ds.shape:", ds_val.output_shapes())
    # print("ds.dtype:", ds)
    steps_per_epoch = ds_val.get_dataset_size()

    netG = get_generator()
    netD = get_discriminator()

    pix2pix = Pix2Pix(generator=netG, discriminator=netD)

    d_loss_fn = D_Loss()
    g_loss_fn = G_Loss()
    d_loss_net = D_WithLossCell(backbone=pix2pix, loss_fn=d_loss_fn)
    g_loss_net = G_WithLossCell(backbone=pix2pix, loss_fn=g_loss_fn)

    # 动态学习率
    # global_step = 80000
    # warmup_epochs = 100
    # num_epochs = 200
    # step_per_epoch = 400
    # lr = Tensor(get_lr(global_step=global_step,
    #                        warmup_epochs=warmup_epochs,
    #                        total_epochs=num_epochs,
    #                        steps_per_epoch=step_per_epoch))

    d_opt = nn.Adam(pix2pix.netD.trainable_params(), learning_rate=get_lr_new(), beta1=0.5, beta2=0.999, loss_scale=1)
    g_opt = nn.Adam(pix2pix.netG.trainable_params(), learning_rate=get_lr_new(), beta1=0.5, beta2=0.999, loss_scale=1)

    train_net = TrainOneStepCell(loss_netD=d_loss_net, loss_netG=g_loss_net, optimizerD=d_opt, optimizerG=g_opt, sens=1)
    train_net.set_train()

    # training loop
    G_losses = []
    D_losses = []

    ckpt_url = "./ckpt_gen/Generator_200.ckpt"
    param_G = load_checkpoint(ckpt_url)
    load_param_into_net(netG, param_G)

    # data_loader = ds.create_dict_iterator(output_numpy=True, num_epochs=args.epoch_num)
    data_loader_val = ds_val.create_dict_iterator(output_numpy=True, num_epochs=args.epoch_num)
    print("Starting Predicting Loop...")
    # for epoch in range(1):
    for i, data in enumerate(data_loader_val):
        input_image = Tensor(data["input_images"])
        target_image = Tensor(data["target_images"])
        # 打印处理后的图片
        save_image(input_image, './input_image/' + str(i))
        save_image(target_image, './target_image/' + str(i))
        print("处理后的图片已保存")
        fake_image = netG(input_image)
        save_image(fake_image, args.predict_dir + str(i + 1))
        print("=======image", i + 1, "saved success=======")




# 之前的predict
'''
if __name__ == '__main__':
    # parser = argparse.ArgumentParser(description='MindSpore pix2pix predicting')
    # parser.add_argument('--device_id', type=int, default=0, help='device id of Ascend (Default: 0)')
    # parser.add_argument('--img_url', type=str, default=None, help='img save path')
    # parser.add_argument('--ckpt_url', type=str, default=None, help='checkpoint load path')
    # args = parser.parse_args()

    # context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    # context.set_context(device_id=args.device_id)
    args = get_args()

    # 加载模型
    # net_G = load_pix2pix('./ckpt_gen/Generator_200.ckpt')
    ckpt_url = "./ckpt_gen/Generator_200.ckpt"
    netG = get_generator()
    # load_ckpt(Gen=netG, ckpt_url=ckpt_url)
    param_G = load_checkpoint(ckpt_url)
    load_param_into_net(netG, param_G)


    # 加载val图片
    # dataset = pix2pixDataset_val(root_dir=args.val_data_dir)
    # ds = create_val_dataset(dataset)
    dataset = pix2pixDataset(root_dir=args.val_data_dir)
    ds = create_train_dataset(dataset)
    print("ds:", ds.get_dataset_size())
    print("ds:", ds.get_col_names())
    print("ds.shape:", ds.output_shapes())
    data_loader = ds.create_dict_iterator()

    # 开始验证
    print("Starting Predicting Loop...")
    for i, data in enumerate(data_loader):
        val_input_image = Tensor(data["input_images"])
        val_target_image = Tensor(data["target_images"])
        # # 打印处理后的图片
        # save_image(val_input_image, './input_image/' + str(i+1))
        # save_image(val_target_image, './target_image/' + str(i+1))
        # print("处理后的图片已保存")
        fake_img = netG(val_input_image)
        # print(fake_img.shape)
        save_image(fake_img, args.predict_dir + str(i + 1))
        print("=======image", i + 1, "saved success=======")

    print("Predict Finished")

'''


