import json
import base64
import argparse
import datetime
import os
import stat
import numpy as np
import mindspore
import mindspore.hypercomplex
from mindspore import nn, context, ops, Tensor
from resnet.resnet18 import ResNet18
from preprocessing.prep_cc import ColorCombinationPreprocessing
from data import preparing_without_val


def create_cifar100_dataset(dataset_dir, batch_size):
    return preparing_without_val(dataset_dir, 'CIFAR-100', batch_size)


def create_cifar10_dataset(dataset_dir, batch_size):
    return preparing_without_val(dataset_dir, 'CIFAR-10', batch_size)


def create_svhn_dataset(dataset_dir, batch_size):
    return preparing_without_val(dataset_dir, 'SVHN', batch_size)


def train(model, dataset, loss_fn, optimizer):
    # Define construct function
    def construct_fn(data, label):
        logits = model(data)
        loss = loss_fn(logits, label)
        return loss, logits

    # Get gradient function
    grad_fn = ops.value_and_grad(construct_fn, None, optimizer.parameters, has_aux=True)

    # Define function of one-step training
    def train_step(data, label):
        (loss, _), grads = grad_fn(data, label)
        loss = ops.depend(loss, optimizer(grads))
        return loss

    train_loss = 0
    size = len(dataset)
    model.set_train()
    for batch, (inputs, targets) in enumerate(dataset):
        label = mindspore.Tensor(targets.numpy(), dtype=mindspore.int32)
        data = mindspore.Tensor(inputs.numpy())
        loss = train_step(data, label)
        train_loss += loss.asnumpy()
        if batch % 100 == 0:
            loss, current = loss.asnumpy(), batch
            print(f"loss: {loss:>7f}  [{current:>3d}/{size:>3d}]")
    train_loss /= size
    print(f"Train: \n Avg loss: {train_loss:>8f} \n")
    return train_loss


def test(model, dataset, loss_fn):
    num_batches = len(dataset)
    model.set_train(False)
    total, test_loss, correct = 0, 0, 0
    for inputs, targets in dataset:
        label = mindspore.Tensor(targets.numpy(), dtype=mindspore.int32)
        data = mindspore.Tensor(inputs.numpy())
        pred = model(data)
        total += len(data)
        test_loss += loss_fn(pred, label).asnumpy()
        correct += (pred.argmax(1) == label).asnumpy().sum()
    test_loss /= num_batches
    correct /= total
    print(f"Test: \n Accuracy: {(100. * correct):>0.2f}%, Avg loss: {test_loss:>8f} \n")
    return correct, test_loss


def cell_to_json(cell: nn.Cell) -> dict:
    obj = {}
    for p in cell.trainable_params() + cell.untrainable_params():
        data = p.asnumpy()
        bin_ = data.tobytes()
        s = base64.b64encode(bin_).decode('ascii')
        shape = list(data.shape)
        obj[p.name] = {
            'data': s,
            'shape': shape,
            'dtype': data.dtype.name
        }
    return obj


def json_to_cell(cell: nn.Cell, json_data: dict) -> None:
    for name in json_data:
        data = json_data[name]
        bytes_ = base64.b64decode(data['data'].encode('ascii'))
        shape = data['shape']
        dt = np.dtype(data['dtype'])
        t = np.frombuffer(bytes_, dtype=dt)
        t = np.reshape(t, shape)
        param = cell.parameters_dict()[name]
        update = nn.ParameterUpdate(param)
        update.phase = 'update_param'
        update(Tensor(t))


def save_checkpoint(net: nn.Cell,
                    optim: nn.Cell,
                    epoch: int,
                    test_acc: [float],
                    test_loss: [float],
                    train_loss: [float],
                    path: str) -> None:
    json_data = {
        'epoch': epoch,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'train_loss': train_loss,
        'model': cell_to_json(net),
        'optim': cell_to_json(optim)
    }
    json_str = json.dumps(json_data)
    flags = os.O_WRONLY | os.O_CREAT
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(path, flags, modes), 'w') as f:
        f.write(json_str)


def load_checkpoint(net: nn.Cell,
                    optim: nn.Cell,
                    test_acc: [],
                    test_loss: [],
                    train_loss: [],
                    path: str) -> int:
    flags = os.O_RDONLY
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(path, flags, modes), 'r') as f:
        json_str = f.readline()
    json_data = json.loads(json_str)
    epoch = json_data['epoch']
    test_acc.extend(json_data['test_acc'])
    test_loss.extend(json_data['test_loss'])
    train_loss.extend(json_data['train_loss'])
    model_data = json_data['model']
    optim_data = json_data['optim']
    json_to_cell(net, model_data)
    json_to_cell(optim, optim_data)
    return epoch


def get_lr_schedule(epoch_start: int, epoch_max: int, lr: float, train_dataset_size: int) -> [float]:
    lr_schedule = nn.cosine_decay_lr(1e-5, lr, epoch_max, 1, epoch_max)
    lr_schedule = [val for val in lr_schedule for _ in range(train_dataset_size)]
    return lr_schedule[epoch_start:]


def save_history(hist: [float], path: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(path, flags, modes), 'w') as f:
        for ep, item in enumerate(hist):
            f.write(f'{ep}) {item}\n')


def main():
    default_batch_size = 64
    default_max_epochs = 200
    default_lr = 0.1
    default_seed = 0
    op_modules = {
        'real': mindspore.nn,
        'dual': mindspore.hypercomplex.dual,
        'complex': mindspore.hypercomplex.complex,
        'double': mindspore.hypercomplex.double,
    }

    parser = argparse.ArgumentParser(description='MindSpore ResNet Testing')
    parser.add_argument(
        '--dataset', default=None, type=str, metavar='DS', required=True,
        help='Path to the dataset folder'
    )
    parser.add_argument(
        '--bs', default=default_batch_size, type=int, metavar='N', required=False,
        help=f'Mini-batch size. Default: {default_batch_size}'
    )
    parser.add_argument(
        '--epoch_max', default=default_max_epochs, type=int, metavar='E', required=False,
        help=f'Max number of epochs. Default: {default_max_epochs}'
    )
    parser.add_argument(
        '--lr', default=default_lr, type=float, metavar='LR', required=False,
        help=f'Starting learning rate. Default: {default_lr}'
    )
    parser.add_argument(
        '--resume', default=None, type=str, metavar='R', required=False,
        help='Path to the checkpoint for resuming. Default: None'
    )
    parser.add_argument(
        '--seed', default=default_seed, type=int, metavar='S', required=False,
        help=f'Seed for the randomizer. Default: {default_seed}'
    )
    parser.add_argument(
        '--algebra', default=None, type=str, metavar='ALG', required=True,
        help="Algebra of the model. Must be one of: 'real', 'dual', 'complex', or 'double'"
    )
    parser.add_argument(
        '--device', default=None, type=int, metavar='DEV', required=True,
        help="Index of device"
    )
    args = parser.parse_args()

    context.set_context(mode=context.GRAPH_MODE, device_target="GPU", device_id=args.device)


    op_module = op_modules.get(args.algebra)
    if op_module is None:
        raise ValueError('Only real, dual, complex and double number domains are supported, '
                         f'but got: algebra={args.algebra}')

    mindspore.set_seed(args.seed)
    np.random.seed(args.seed)

    # Process the CV dataset.
    if 'CIFAR-100' in args.dataset:
        ds = 'cifar100'
        create_dataset = create_cifar100_dataset
    elif 'CIFAR-10' in args.dataset:
        ds = 'cifar10'
        create_dataset = create_cifar10_dataset
    elif 'SVHN' in args.dataset:
        ds = 'svhn'
        create_dataset = create_svhn_dataset
    else:
        raise ValueError('Only CIFAR-100, CIFAR-10 and SVHN datasets are supported, '
                         f'but got dataset={args.dataset}')
    train_dataset, test_dataset, num_classes = create_dataset(args.dataset, args.bs)

    # Initialize hypercomplex model
    print(f'Building {args.algebra} model')
    net = ResNet18(ops=op_module, num_classes=num_classes, in_channels=3)
    if args.algebra != 'real':
        net = ColorCombinationPreprocessing(net)

    lr_schedule = get_lr_schedule(0, args.epoch_max, args.lr, len(train_dataset))

    # Initialize loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optim = nn.SGD(
        net.trainable_params(),
        learning_rate=lr_schedule,
        momentum=0.1,
        weight_decay=5e-4
    )

    epoch_start = 0
    best_acc = 0.
    test_acc, test_loss, train_loss = [], [], []
    if args.resume is not None:
        print(f'Loading checkpoint: {args.resume}')
        epoch_start = load_checkpoint(net, optim, test_acc, test_loss, train_loss, args.resume)
        best_acc = max(test_acc)

    # for img, lbl, _ in test_dataset.create_tuple_iterator():
    for img, lbl in test_dataset:
        print(f"Shape of image [N, C, H, W]: {img.shape} {img.dtype}")
        print(f"Shape of label: {lbl.shape} {lbl.dtype}")
        break

    name = f"{ds}_{args.algebra}_seed{args.seed}"
    print(f'name = {name}')
    print(f'epochs = {epoch_start + 1} - {args.epoch_max}')
    start = datetime.datetime.now()
    for t in range(epoch_start, args.epoch_max):
        if (t - epoch_start) % 5 == 1:
            elapsed = datetime.datetime.now() - start
            estimated = start + elapsed * (args.epoch_max - epoch_start) / (t - epoch_start)
            print(f'\nETA: {estimated:%Y-%m-%d %H:%M:%S}')
        print(f"Epoch {t + 1}\n------------------------------- {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
        loss = train(net, train_dataset, criterion, optim)
        train_loss.append(loss)
        acc, loss = test(net, test_dataset, criterion)
        test_acc.append(acc)
        test_loss.append(loss)
        save_checkpoint(
            net, optim, t + 1, test_acc, test_loss, train_loss, f'./results/checkpoints/checkpoint_{name}.ckpt'
        )
        if acc > best_acc:
            print(f'Best acc is now {acc}')
            best_acc = acc
            save_checkpoint(
                net, optim, t + 1, test_acc, test_loss, train_loss, f'./results/checkpoints/best_model_{name}.ckpt'
            )

        save_history(train_loss, f'./results/train_loss/train_loss_{name}.txt')
        save_history(test_acc, f'./results/test_acc/test_acc_{name}.txt')
        save_history(test_loss, f'./results/test_loss/test_loss_{name}.txt')
    print("Done!")


if __name__ == "__main__":
    main()
