import torch
import torch.nn as nn
import time
import os
import numpy as np
from tools import builder
from utils import misc, dist_utils
from utils.logger import *
from utils.AverageMeter import AverageMeter


class Seg_Metric:
    def __init__(self, miou=0., acc=0.):
        if type(miou).__name__ == 'dict':
            self.miou = miou['miou']
            self.acc = miou['acc']
        else:
            self.miou = miou
            self.acc = acc

    def better_than(self, other):
        return self.miou > other.miou

    def state_dict(self):
        return {'miou': self.miou, 'acc': self.acc}


def compute_miou(pred, target, num_classes):
    """Compute mean IoU per-class and overall."""
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)

    ious = []
    for cls in range(num_classes):
        pred_inds = (pred == cls)
        target_inds = (target == cls)
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        if union > 0:
            ious.append(intersection / union)
        else:
            ious.append(torch.tensor(1.0, device=pred.device))  # void class
    return torch.tensor(ious).mean().item()


def run_net(args, config, train_writer=None, val_writer=None):
    logger = get_logger(args.log_name)

    # Build datasets
    (train_sampler, train_dataloader), (_, val_dataloader) = \
        builder.dataset_builder(args, config.dataset.train), \
        builder.dataset_builder(args, config.dataset.val)

    # Build model
    base_model = builder.model_builder(config.model)
    if args.use_gpu:
        base_model.to(args.local_rank)

    # Parameter setting
    start_epoch = 0
    best_metrics = Seg_Metric(miou=0., acc=0.)
    metrics = Seg_Metric(miou=0., acc=0.)

    # Resume ckpts
    if args.resume:
        start_epoch, best_metric = builder.resume_model(base_model, args, logger=logger)
        best_metrics = Seg_Metric(best_metric)
    elif args.start_ckpts is not None:
        builder.load_model(base_model, args.start_ckpts, logger=logger)

    # DDP
    if args.distributed:
        if args.sync_bn:
            base_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(base_model)
            print_log('Using Synchronized BatchNorm ...', logger=logger)
        base_model = nn.parallel.DistributedDataParallel(
            base_model, device_ids=[args.local_rank % torch.cuda.device_count()],
            find_unused_parameters=True
        )
        print_log('Using Distributed Data parallel ...', logger=logger)
    else:
        print_log('Using Data parallel ...', logger=logger)
        base_model = nn.DataParallel(base_model).cuda()

    # Optimizer & scheduler
    optimizer, scheduler = builder.build_opti_sche(base_model, config)

    if args.resume:
        builder.resume_optimizer(optimizer, args, logger=logger)

    # Training
    base_model.zero_grad()
    num_classes = config.model.seg_classes

    for epoch in range(start_epoch, config.max_epoch + 1):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        base_model.train()

        epoch_start_time = time.time()
        batch_start_time = time.time()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter(['Loss'])

        num_iter = 0
        n_batches = len(train_dataloader)

        for idx, (taxonomy_ids, model_ids, data) in enumerate(train_dataloader):
            num_iter += 1
            n_itr = epoch * n_batches + idx

            data_time.update(time.time() - batch_start_time)

            points = data[0].cuda()
            labels = data[1].cuda()  # (B, N) — per-point labels
            npoints = config.npoints

            # FPS sampling if needed
            if points.size(1) != npoints:
                points = misc.fps(points, npoints)

            assert points.size(1) == npoints

            # Forward pass: seg_logits: (B, C, N)
            seg_logits = base_model(points)
            loss, _ = base_model.module.get_loss_acc(seg_logits, labels)

            loss.backward()

            if num_iter == config.step_per_update:
                num_iter = 0
                optimizer.step()
                base_model.zero_grad()

            if args.distributed:
                loss = dist_utils.reduce_tensor(loss, args)
                losses.update([loss.item() * 1000])
            else:
                losses.update([loss.item() * 1000])

            if args.distributed:
                torch.cuda.synchronize()

            if train_writer is not None:
                train_writer.add_scalar('Loss/Batch/Loss', loss.item(), n_itr)

            batch_time.update(time.time() - batch_start_time)
            batch_start_time = time.time()

            if idx % 20 == 0:
                print_log(
                    '[Epoch %d/%d][Batch %d/%d] BatchTime=%.3f(s) DataTime=%.3f(s) Losses=%s lr=%.6f' %
                    (epoch, config.max_epoch, idx + 1, n_batches,
                     batch_time.val(), data_time.val(),
                     ['%.4f' % l for l in losses.val()],
                     optimizer.param_groups[0]['lr']),
                    logger=logger
                )

        if isinstance(scheduler, list):
            for item in scheduler:
                item.step(epoch)
        else:
            scheduler.step(epoch)

        epoch_end_time = time.time()
        print_log(
            '[Training] EPOCH: %d EpochTime=%.3f(s) Losses=%s lr=%.6f' %
            (epoch, epoch_end_time - epoch_start_time,
             ['%.4f' % l for l in losses.avg()],
             optimizer.param_groups[0]['lr']),
            logger=logger
        )

        # Validation
        if epoch % args.val_freq == 0 and epoch > 0:
            metrics = validate(base_model, val_dataloader, epoch, val_writer, args, config, num_classes, logger=logger)

            if metrics.better_than(best_metrics):
                best_metrics = metrics
                builder.save_checkpoint(
                    base_model, optimizer, epoch, metrics, best_metrics,
                    'ckpt-best', args, logger=logger
                )
            print_log(
                '[Validation] EPOCH: %d, mIoU: %.4f, Acc: %.4f, Best mIoU: %.4f' %
                (epoch, metrics.miou, metrics.acc, best_metrics.miou),
                logger=logger
            )

        builder.save_checkpoint(
            base_model, optimizer, epoch, metrics, best_metrics,
            'ckpt-last', args, logger=logger
        )

    if train_writer is not None:
        train_writer.close()
    if val_writer is not None:
        val_writer.close()


def validate(base_model, val_dataloader, epoch, val_writer, args, config, num_classes, logger=None):
    print_log(f'[VALIDATION] Start validating epoch {epoch}', logger=logger)
    base_model.eval()

    all_pred = []
    all_target = []
    npoints = config.npoints

    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(val_dataloader):
            points = data[0].cuda()
            labels = data[1].cuda()  # (B, N)

            if points.size(1) != npoints:
                points = misc.fps(points, npoints)

            seg_logits = base_model(points)  # (B, C, N)
            pred = seg_logits.argmax(1)      # (B, N)

            all_pred.append(pred.cpu())
            all_target.append(labels.cpu())

    all_pred = torch.cat(all_pred, dim=0)
    all_target = torch.cat(all_target, dim=0)

    # Compute per-point accuracy and mIoU
    acc = (all_pred == all_target).float().mean().item() * 100
    miou = compute_miou(all_pred, all_target, num_classes) * 100

    print_log(f'[Validation] EPOCH: %d, Acc: %.4f, mIoU: %.4f' % (epoch, acc, miou), logger=logger)

    if val_writer is not None:
        val_writer.add_scalar('Metric/mIoU', miou, epoch)
        val_writer.add_scalar('Metric/Acc', acc, epoch)

    if args.distributed:
        torch.cuda.synchronize()

    return Seg_Metric(miou=miou, acc=acc)
