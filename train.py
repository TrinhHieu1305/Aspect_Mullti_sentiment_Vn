import os
os.environ["CUDA_VISIBLE_DEVICES"] = "9"
import torch
import time
from tqdm import tqdm
from opts import parse_opts
from core.dataset import MMDataLoader
from core.scheduler import get_scheduler
from core.utils import AverageMeter, setup_seed, ConfigLogging, save_print_results, calculate_u_test
from models.OverallModal import build_model
from core.metric import MetricsTop


opt = parse_opts()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(parse_args):
    opt = parse_args

    log_path = os.path.join(opt.log_path, opt.datasetName.upper())
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    log_file = os.path.join(log_path, time.strftime('%Y-%m-%d-%H:%M:%S' + '.log'))
    logger = ConfigLogging(log_file)
    logger.info(opt)    # 保存当前模型参数

    setup_seed(opt.seed)
    # Ensure seq_lens is set for model construction (T, V, A)
    if not hasattr(opt, 'seq_lens') or len(opt.seq_lens) != 3:
        logger.info("opt.seq_lens is not set or invalid; using default [50, 232, 925]")
        opt.seq_lens = [50, 232, 925]

    model = build_model(opt).to(device)
    model.preprocess_model(pretrain_path={
        'T': "./pretrainedModel/KnowledgeInjectPretraining/SIMS/SIMS_T_MAE-0.278_Corr-0.765.pth",
        'V': "./pretrainedModel/KnowledgeInjectPretraining/SIMS/SIMS_V_MAE-0.522_Corr-0.520.pth",
        'A': "./pretrainedModel/KnowledgeInjectPretraining/SIMS/SIMS_A_MAE-0.516_Corr-0.261.pth"
    })      # 加载预训练权重并冻结参数
    dataLoader = MMDataLoader(opt)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt.lr,
        weight_decay=opt.weight_decay
    )

    loss_fn = torch.nn.MSELoss() # 损失函数采用均方误差（MSE），用于回归任务
    metrics = MetricsTop().getMetics(opt.datasetName) # 根据数据集名称获取评估指标函数
    scheduler_warmup = get_scheduler(optimizer, opt.n_epochs) # 构建学习率调度器，支持warmup

    for epoch in range(1, opt.n_epochs+1): # 训练主循环，遍历所有epoch
        train_results = train(model, dataLoader['train'], optimizer, loss_fn, epoch, metrics) # 训练阶段
        valid_results = evaluate(model, dataLoader['valid'], optimizer, loss_fn, epoch, metrics) # 验证阶段
        test_results = test(model, dataLoader['test'], optimizer, loss_fn, epoch, metrics)       # 测试阶段
        save_print_results(opt, logger, train_results, valid_results, test_results)              # 保存并打印本轮结果
        scheduler_warmup.step()      # 更新学习率（调度器步进）


def train(model, train_loader, optimizer, loss_fn, epoch, metrics):
    train_pbar = tqdm(train_loader) # 进度条
    losses = AverageMeter() # 平均损失计算器
    y_pred, y_true = [], [] # 预测值和真实值列表

    model.train()
    for data in train_pbar:
        inputs = {
            'V': data['vision'].to(device),
            'A': data['audio'].to(device),
            'T': data['text'].to(device),
            'mask': { # 各模态的padding mask
                'V': data['vision_padding_mask'][:, 1:data['vision'].shape[1]+1].to(device),
                'A': data['audio_padding_mask'][:, 1:data['audio'].shape[1]+1].to(device),
                'T': []
            }
        }
        label = data['labels']['M'].to(device) # 多模态情感标签
        label = label.view(-1, 1) # 把 label 的形状改成 (N, 1)
        copy_label = label.clone().detach() # 复制一份标签用于对比学习，并且不计算梯度
        batchsize = inputs['V'].shape[0] # 当前批次大小以视频模态为准
        output, nce_loss = model(inputs, copy_label) # # 前向传播，得到预测结果和对比损失（NCE loss）

        loss_re = loss_fn(output, label) # 主任务损失（MSE）
        loss = loss_re + 0.1 * nce_loss # 总损失为主任务损失加权的对比损失
        losses.update(loss.item(), batchsize) # 更新平均损失
        loss.backward() # 反向传播计算梯度

        optimizer.step() # 优化器更新参数
        optimizer.zero_grad() # 梯度清零

        y_pred.append(output.cpu()) # 收集预测值
        y_true.append(label.cpu()) # 收集真实值

        train_pbar.set_description('train') # 设置进度条描述
        train_pbar.set_postfix({ # 显示当前epoch、平均损失和学习率
            'epoch': '{}'.format(epoch),
            'loss': '{:.5f}'.format(losses.value_avg),
            'lr:': '{:.2e}'.format(optimizer.state_dict()['param_groups'][0]['lr'])
        })

    pred, true = torch.cat(y_pred), torch.cat(y_true) # 拼接所有batch的预测和标签
    train_results = metrics(pred, true) # 计算本轮训练指标（如MAE、相关系数等）

    return train_results


def evaluate(model, eval_loader, optimizer, loss_fn, epoch, metrics):
    test_pbar = tqdm(eval_loader) # 进度条
    losses = AverageMeter() # 用于统计本轮验证的平均损失
    y_pred, y_true = [], []

    model.eval() # 设置模型为评估模式
    with torch.no_grad(): # 评估时不计算梯度，节省内存
        for data in test_pbar: # 遍历验证集
            inputs = {
                'V': data['vision'].to(device),
                'A': data['audio'].to(device),
                'T': data['text'].to(device),
                'mask': { # 各模态的padding mask
                    'V': data['vision_padding_mask'][:, 1:data['vision'].shape[1]+1].to(device),
                    'A': data['audio_padding_mask'][:, 1:data['audio'].shape[1]+1].to(device),
                    'T': []
                }
            }
            label = data['labels']['M'].to(device)
            label = label.view(-1, 1)
            batchsize = inputs['V'].shape[0]

            output, _ = model(inputs, None)
            y_pred.append(output.cpu())
            y_true.append(label.cpu())

            loss = loss_fn(output, label)
            losses.update(loss.item(), batchsize)

            test_pbar.set_description('eval') # 设置进度条左侧描述
            test_pbar.set_postfix({ # 设置进度条右侧动态显示信息
                'epoch': '{}'.format(epoch),
                'loss': '{:.5f}'.format(losses.value_avg),
                'lr:': '{:.2e}'.format(optimizer.state_dict()['param_groups'][0]['lr'])
            })

        pred, true = torch.cat(y_pred), torch.cat(y_true)
        valid_results = metrics(pred, true)

    return valid_results


def test(model, test_loader, optimizer, loss_fn, epoch, metrics):
    test_pbar = tqdm(test_loader)
    losses = AverageMeter()
    y_pred, y_true = [], []

    model.eval()
    with torch.no_grad(): # 不计算梯度，节省内存
        for data in test_pbar:
            inputs = {
                'V': data['vision'].to(device),
                'A': data['audio'].to(device),
                'T': data['text'].to(device),
                'mask': {
                    'V': data['vision_padding_mask'][:, 1:data['vision'].shape[1]+1].to(device),
                    'A': data['audio_padding_mask'][:, 1:data['audio'].shape[1]+1].to(device),
                    'T': []
                }
            }
            ids = data['id']
            label = data['labels']['M'].to(device)
            label = label.view(-1, 1)
            batchsize = inputs['V'].shape[0]

            output, _ = model(inputs, None)
            y_pred.append(output.cpu())
            y_true.append(label.cpu())

            loss = loss_fn(output, label)
            losses.update(loss.item(), batchsize)

            test_pbar.set_description('test')
            test_pbar.set_postfix({
                'epoch': '{}'.format(epoch),
                'loss': '{:.5f}'.format(losses.value_avg),
                'lr:': '{:.2e}'.format(optimizer.state_dict()['param_groups'][0]['lr'])
            })

        pred, true = torch.cat(y_pred), torch.cat(y_true)
        if epoch == 11:
            calculate_u_test(pred, true)
        test_results = metrics(pred, true)

    return test_results


if __name__ == '__main__':
    main(opt)
