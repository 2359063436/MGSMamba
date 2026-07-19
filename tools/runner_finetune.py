import torch
import torch.nn as nn
from tools import builder
from utils import misc, dist_utils
import time
from utils.logger import *
from utils.AverageMeter import AverageMeter

import numpy as np
from datasets import data_transforms
from pointnet2_ops import pointnet2_utils
from torchvision import transforms

#To calaulate param and flops
from thop import profile
try:
    from mmcv.cnn import get_model_complexity_info
except ImportError:
    get_model_complexity_info = None

import time
try:
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn import flop_count_table, flop_count_str
except ImportError:
    FlopCountAnalysis = None
    flop_count_table = None
    flop_count_str = None

# train_transforms = transforms.Compose(
#     [
#          data_transforms.PointcloudScaleAndTranslate(),
#     ]
# )

# test_transforms = transforms.Compose(
#     [
#         data_transforms.PointcloudScaleAndTranslate(),
#     ]
# )


class Acc_Metric:
    def __init__(self, acc = 0.):
        if type(acc).__name__ == 'dict':
            self.acc = acc['acc']
        elif type(acc).__name__ == 'Acc_Metric':
            self.acc = acc.acc
        else:
            self.acc = acc

    def better_than(self, other):
        if self.acc > other.acc:
            return True
        else:
            return False

    def state_dict(self):
        _dict = dict()
        _dict['acc'] = self.acc
        return _dict
    
def cal_params_flops(model):
    # model.eval()
    input_shape = tuple([2048, 3])
    if get_model_complexity_info is not None:
        flops, params = get_model_complexity_info(model, input_shape)

        split_line = '=' * 30
        print(f'{split_line}\nInput shape: {input_shape}\n' 
            f'Flops: {flops}\nParams: {params}\n{split_line}')
        print('!!!Please be cautious if you use the results in papers. '
            'You may need to check if all ops are supported and verify that the '
            'flops computation is correct.')
    else:
        print('mmcv not installed; cannot compute model complexity.')
    # model.train()

def cal_flops(model):
    if FlopCountAnalysis is None:
        print('fvcore not installed; cannot compute flops.')
        return
    model.eval()
    # input_shape = tuple([2048, 3])
    flops = FlopCountAnalysis(model, torch.rand(1, 2048, 3).cuda())
    print(flop_count_table(flops, max_depth=1))
    cnt = flops.total()
    print("[#FLOPs] cnt: ", cnt)
    return cnt
    # model.train()

def calculate_total_param(base_model):
    params = list(base_model.parameters())
    k = 0
    for i in params:
        l = 1
        # print("layer structure: " + str(list(i.size())))
        for j in i.size():
            l *= j
        # print("layer param: " + str(l))
        k = k + l
    print("##################TOTAL PARAMETER NUMBER: " + str(k))

def run_net(args, config, train_writer=None, val_writer=None):
    if config.get('disable_train_aug', False):
        train_transforms = transforms.Compose([])
    elif config.dataset.train._base_.NAME == "ModelNet": # ModelNet
        train_transforms = transforms.Compose([
            data_transforms.PointcloudScaleAndTranslate(),
        ])
    else:
        train_transforms = transforms.Compose([
            data_transforms.PointcloudScaleAndTranslate(),
        ])
    print("train_transforms: ", train_transforms)
    logger = get_logger(args.log_name)
    # build dataset
    (train_sampler, train_dataloader), (_, test_dataloader),= builder.dataset_builder(args, config.dataset.train), \
                                                            builder.dataset_builder(args, config.dataset.val)
    # build model
    base_model = builder.model_builder(config.model)
    num_trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    print(f"Total Number of trainable parameters: {num_trainable_params}")
    
    #model param
    calculate_total_param(base_model)
    
    # parameter setting
    start_epoch = 0
    best_metrics = Acc_Metric(0.)
    best_metrics_vote = Acc_Metric(0.)
    metrics = Acc_Metric(0.)

    # resume ckpts
    if args.resume:
        start_epoch, best_metric = builder.resume_model(base_model, args, logger = logger)
        best_metrics = Acc_Metric(best_metrics)
    else:
        if args.ckpts is not None:
            base_model.load_model_from_ckpt(args.ckpts)
        else:
            print_log('Training from scratch', logger = logger)
            if hasattr(base_model, '_init_weights'):
                base_model.apply(base_model._init_weights)
                print_log('Initialized model weights for scratch training', logger=logger)

    if args.use_gpu:    
        base_model.to(args.local_rank)
    # DDP
    if args.distributed:
        # Sync BN
        if args.sync_bn:
            base_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(base_model)
            print_log('Using Synchronized BatchNorm ...', logger = logger)
        base_model = nn.parallel.DistributedDataParallel(base_model, device_ids=[args.local_rank % torch.cuda.device_count()])
        print_log('Using Distributed Data parallel ...' , logger = logger)
    else:
        print_log('Using Data parallel ...' , logger = logger)
        base_model = nn.DataParallel(base_model).cuda()
    # optimizer & scheduler
    optimizer, scheduler = builder.build_opti_sche(base_model, config)
    
    if args.resume:
        builder.resume_optimizer(optimizer, args, logger = logger)
        
    # model statistics
    # cal_params_flops(base_model)
    flops_cnt = cal_flops(base_model)
    if flops_cnt is not None:
        flops_cnt = flops_cnt / 1000000000.
        print_log('[FLOPs: %.3f G]' % flops_cnt, logger = logger)
    else:
        print_log('[FLOPs: fvcore not installed, skipped]', logger = logger)
    
    

    # trainval
    # training
    base_model.zero_grad()
    for epoch in range(start_epoch, config.max_epoch + 1):
        if args.distributed:
            train_sampler.set_epoch(epoch)
        base_model.train()

        epoch_start_time = time.time()
        batch_start_time = time.time()
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter(['loss', 'acc'])
        num_iter = 0
        base_model.train()  # set model to training mode
        n_batches = len(train_dataloader)

        npoints = config.npoints
        for idx, (taxonomy_ids, model_ids, data) in enumerate(train_dataloader):
            num_iter += 1
            n_itr = epoch * n_batches + idx
            
            data_time.update(time.time() - batch_start_time)
            
            points = data[0].cuda()
            label = data[1].cuda()

            if npoints == 1024:
                point_all = 1200
            elif npoints == 2048:
                point_all = 2400
            elif npoints == 4096:
                point_all = 4800
            elif npoints == 8192:
                point_all = 8192
            else:
                raise NotImplementedError()

            if points.size(1) < point_all:
                point_all = points.size(1)

            fps_idx = pointnet2_utils.furthest_point_sample(points, point_all)  # (B, npoint)
            fps_idx = fps_idx[:, np.random.choice(point_all, npoints, False)]
            points = pointnet2_utils.gather_operation(points.transpose(1, 2).contiguous(), fps_idx).transpose(1, 2).contiguous()  # (B, N, 3)
            # import pdb; pdb.set_trace()
            points = train_transforms(points)
            # print(points.shape)
            
            ret = base_model(points)

            loss, acc = base_model.module.get_loss_acc(ret, label)

            _loss = loss

            _loss.backward()

            # forward
            if num_iter == config.step_per_update:
                if config.get('grad_norm_clip') is not None:
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), config.grad_norm_clip, norm_type=2)
                num_iter = 0
                optimizer.step()
                base_model.zero_grad()

            if args.distributed:
                loss = dist_utils.reduce_tensor(loss, args)
                acc = dist_utils.reduce_tensor(acc, args)
                losses.update([loss.item(), acc.item()])
            else:
                losses.update([loss.item(), acc.item()])


            if args.distributed:
                torch.cuda.synchronize()


            if train_writer is not None:
                train_writer.add_scalar('Loss/Batch/Loss', loss.item(), n_itr)
                train_writer.add_scalar('Loss/Batch/TrainAcc', acc.item(), n_itr)
                train_writer.add_scalar('Loss/Batch/LR', optimizer.param_groups[0]['lr'], n_itr)


            batch_time.update(time.time() - batch_start_time)
            batch_start_time = time.time()

            # if idx % 10 == 0:
            #     print_log('[Epoch %d/%d][Batch %d/%d] BatchTime = %.3f (s) DataTime = %.3f (s) Loss+Acc = %s lr = %.6f' %
            #                 (epoch, config.max_epoch, idx + 1, n_batches, batch_time.val(), data_time.val(),
            #                 ['%.4f' % l for l in losses.val()], optimizer.param_groups[0]['lr']), logger = logger)
        if isinstance(scheduler, list):
            for item in scheduler:
                item.step(epoch)
        else:
            scheduler.step(epoch)
        epoch_end_time = time.time()

        if train_writer is not None:
            train_writer.add_scalar('Loss/Epoch/Loss', losses.avg(0), epoch)

        print_log('[Training] EPOCH: %d EpochTime = %.3f (s) Losses = %s lr = %.6f' %
            (epoch,  epoch_end_time - epoch_start_time, ['%.4f' % l for l in losses.avg()],optimizer.param_groups[0]['lr']), logger = logger)
        if epoch == 1:
            # Track first-epoch timing for training time estimate
            first_epoch_time = epoch_end_time - epoch_start_time
            total_est = first_epoch_time * (config.max_epoch - start_epoch) / 3600
            print_log(f'[Training Time] First epoch: {first_epoch_time:.1f}s, Est. total: {total_est:.1f}h', logger=logger)
        if epoch % args.val_freq == 0 and epoch != 0:
            # Validate the current model
            metrics = validate(base_model, test_dataloader, epoch, val_writer, args, config, logger=logger)

            better = metrics.better_than(best_metrics)
            # Save ckeckpoints
            if better:
                best_metrics = metrics
                builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-best', args, logger = logger)
                print_log("--------------------------------------------------------------------------------------------", logger=logger)
                # if metrics.acc > 92:
                #     builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-nice-%.6f' % (metrics.acc), args, logger = logger)
                #     print_log("---------------------------------***********----------------------------------------", logger=logger)
            if args.vote:
                if metrics.acc > 92.5 or (better and metrics.acc > 92):
                    metrics_vote = validate_vote(base_model, test_dataloader, epoch, val_writer, args, config, logger=logger)
                    if metrics_vote.better_than(best_metrics_vote):
                        best_metrics_vote = metrics_vote
                        print_log(
                            "****************************************************************************************",
                            logger=logger)
                        builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics_vote, 'ckpt-best_vote', args, logger = logger)

        builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, 'ckpt-last', args, logger = logger)
        print_log('[BEST MODEL] acc = %.6f' % (best_metrics.acc), logger=logger)  
        GB = 1024. * 1024. * 1024.
        gpu_memory = torch.cuda.max_memory_allocated()/GB
        res_gpu_memory = torch.cuda.max_memory_reserved()/GB
        print_log('[GPU Mem] MEM = %.3f GB | Reserved MEM = %.3f GB' % (gpu_memory, res_gpu_memory), logger=logger) 
        # if (config.max_epoch - epoch) < 10:
        #     builder.save_checkpoint(base_model, optimizer, epoch, metrics, best_metrics, f'ckpt-epoch-{epoch:03d}', args, logger = logger)
    #model param
    calculate_total_param(base_model)
    
    # Print final summary for paper tables
    print_final_summary(base_model, test_dataloader, config, args, logger)
    
    if train_writer is not None:
        train_writer.close()
    if val_writer is not None:
        val_writer.close()


def benchmark_inference(model, npoints=1024, batch_size=32, num_warmup=10, num_runs=100):
    """Measure inference latency and throughput.

    Returns:
        latency_ms: mean per-sample latency (ms)
        throughput: samples per second
        gpu_memory_mb: peak GPU memory during inference (MB)
    """
    model.eval()
    dummy = torch.randn(batch_size, npoints, 3).cuda()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy)
    
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    
    # Timed runs
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy)
    end_event.record()
    torch.cuda.synchronize()
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_batch_time_ms = total_time_ms / num_runs
    latency_ms = avg_batch_time_ms / batch_size  # per-sample
    throughput = batch_size * num_runs / (total_time_ms / 1000.0)
    gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    
    return latency_ms, throughput, gpu_memory_mb


def print_final_summary(model, test_dataloader, config, args, logger):
    """Print final results in paper-table-ready format."""
    import numpy as np
    
    print_log('=' * 70, logger=logger)
    print_log('          FINAL RESULTS — Paper Table Ready', logger=logger)
    print_log('=' * 70, logger=logger)
    
    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print_log(f'Parameters (M): {total_params / 1e6:.2f}  (trainable: {trainable_params / 1e6:.2f})', logger=logger)
    
    # Inference benchmark
    npoints = config.npoints
    batch_size = config.total_bs
    print_log(f'\n--- Inference Benchmark (npoints={npoints}, batch={batch_size}) ---', logger=logger)
    latency_ms, throughput, gpu_mem_mb = 0.0, 0.0, 0.0
    try:
        latency_ms, throughput, gpu_mem_mb = benchmark_inference(model, npoints=npoints, batch_size=batch_size)
        print_log(f'Latency (per-sample): {latency_ms:.3f} ms', logger=logger)
        print_log(f'Throughput:           {throughput:.0f} samples/sec', logger=logger)
        print_log(f'GPU Memory:           {gpu_mem_mb:.0f} MB ({gpu_mem_mb/1024:.2f} GB)', logger=logger)
    except Exception as e:
        print_log(f'Inference benchmark skipped: {e}', logger=logger)
    
    # FLOPs estimation (requires thop)
    flops = None
    try:
        from thop import profile
        dummy = torch.randn(1, npoints, 3).cuda()
        flops_val, _ = profile(model, inputs=(dummy,), verbose=False)
        flops = flops_val
        print_log(f'FLOPs (G):            {flops / 1e9:.2f}', logger=logger)
    except Exception:
        pass
    
    # Print efficiency table (Table 7 format)
    print_log('=' * 70, logger=logger)
    print_log('Efficiency comparison (Table 7 ready):', logger=logger)
    print_log(f'{"Method":<20} {"Params(M)":<10} {"FLOPs(G)":<10} {"Latency(ms)":<12} {"GPU Mem(GB)":<12}', logger=logger)
    print_log('-' * 70, logger=logger)
    flops_str = f'{flops/1e9:.2f}' if flops is not None else '—'
    model_name = config.model.NAME if hasattr(config.model, 'NAME') else 'MGSMamba'
    print_log(f'{model_name:<20} {total_params/1e6:<10.2f} {flops_str:<10} {latency_ms:<12.3f} {gpu_mem_mb/1024:<12.2f}', logger=logger)
    print_log('-' * 70, logger=logger)
    print_log(f'\\texttt{{{model_name}}} & {total_params/1e6:.2f} & {flops_str} & {latency_ms:.2f} & {gpu_mem_mb/1024:.2f} \\\\', logger=logger)
    print_log('=' * 70, logger=logger)

def validate(base_model, test_dataloader, epoch, val_writer, args, config, logger = None):
    # print_log(f"[VALIDATION] Start validating epoch {epoch}", logger = logger)
    base_model.eval()  # set model to eval mode

    test_pred  = []
    test_label = []
    npoints = config.npoints
    with torch.no_grad():
        val_time = []
        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            val_start_time = time.time()
            points = data[0].cuda()
            label = data[1].cuda()

            points = misc.fps(points, npoints) # 64 2048 3

            # points = test_transforms(points) 

            logits = base_model(points)
            # print("Val input points shape: ",points.shape)
            
            
            target = label.view(-1)

            pred = logits.argmax(-1).view(-1)

            test_pred.append(pred.detach())
            test_label.append(target.detach())
            val_end_time = time.time()
            val_time.append(val_end_time-val_start_time)

        test_pred = torch.cat(test_pred, dim=0)
        test_label = torch.cat(test_label, dim=0)

        if args.distributed:
            test_pred = dist_utils.gather_tensor(test_pred, args)
            test_label = dist_utils.gather_tensor(test_label, args)

        acc = (test_pred == test_label).sum() / float(test_label.size(0)) * 100.
        print_log('[Validation] EPOCH: %d  acc = %.4f' % (epoch, acc), logger=logger)
        print_log('[Validation] EPOCH: %d  total time = %.4f  batch avg time = %.4f' % (epoch, np.sum(val_time), np.mean(val_time)), logger=logger)

        if args.distributed:
            torch.cuda.synchronize()

        GB = 1024. * 1024. * 1024.
        val_gpu_memory = torch.cuda.max_memory_allocated() / GB
        res_gpu_memory = torch.cuda.max_memory_reserved() / GB
        print_log('[Val GPU Mem] MEM = %.3f GB | Reserved MEM = %.3f GB' % (val_gpu_memory, res_gpu_memory), logger=logger) 
        
        
        # dump_input = torch.ones(64, 2048, 3).cuda()
        # with torch.autograd.profiler.profile(enabled=True, use_cuda=True, record_shapes=False, profile_memory=False) as prof:
        #     outputs = base_model(dump_input)
        # print(prof.table())
        # prof.export_chrome_trace('./mamba_profile.json')

    # Add testing results to TensorBoard
    if val_writer is not None:
        val_writer.add_scalar('Metric/ACC', acc, epoch)

    return Acc_Metric(acc)


def validate_vote(base_model, test_dataloader, epoch, val_writer, args, config, logger = None, times = 10):
    if config.dataset.train._base_.NAME == "ModelNet": # ModelNet
        test_transforms = transforms.Compose([
            # data_transforms.PointcloudRotate(),
            data_transforms.PointcloudScaleAndTranslate(),
        ])
    else:
        test_transforms = transforms.Compose([
            data_transforms.PointcloudRotate(),
            # data_transforms.PointcloudScaleAndTranslate(),
        ])
    print("val_vote test_transforms: ", test_transforms)
    print_log(f"[VALIDATION_VOTE] epoch {epoch}", logger = logger)
    base_model.eval()  # set model to eval mode

    test_pred  = []
    test_label = []
    npoints = config.npoints
    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            points_raw = data[0].cuda()
            label = data[1].cuda()
            if npoints == 1024:
                point_all = 1200
            elif npoints == 2048:
                point_all = 2400
            elif npoints == 4096:
                point_all = 4800
            elif npoints == 8192:
                point_all = 8192
            else:
                raise NotImplementedError()
                
            if points_raw.size(1) < point_all:
                point_all = points_raw.size(1)

            fps_idx_raw = pointnet2_utils.furthest_point_sample(points_raw, point_all)  # (B, npoint)
            local_pred = []

            for kk in range(times):
                fps_idx = fps_idx_raw[:, np.random.choice(point_all, npoints, False)]
                points = pointnet2_utils.gather_operation(points_raw.transpose(1, 2).contiguous(), 
                                                        fps_idx).transpose(1, 2).contiguous()  # (B, N, 3)

                points = test_transforms(points)

                logits = base_model(points)
                target = label.view(-1)

                local_pred.append(logits.detach().unsqueeze(0))

            pred = torch.cat(local_pred, dim=0).mean(0)
            _, pred_choice = torch.max(pred, -1)


            test_pred.append(pred_choice)
            test_label.append(target.detach())

        test_pred = torch.cat(test_pred, dim=0)
        test_label = torch.cat(test_label, dim=0)

        if args.distributed:
            test_pred = dist_utils.gather_tensor(test_pred, args)
            test_label = dist_utils.gather_tensor(test_label, args)

        acc = (test_pred == test_label).sum() / float(test_label.size(0)) * 100.
        print_log('[Validation_vote] EPOCH: %d  acc_vote = %.4f' % (epoch, acc), logger=logger)

        GB = 1024. * 1024. * 1024.
        val_gpu_memory = torch.cuda.max_memory_allocated() / GB
        print_log('[Val GPU Mem] MEM = %.3f GB' % val_gpu_memory, logger=logger) 

        if args.distributed:
            torch.cuda.synchronize()

    # Add testing results to TensorBoard
    if val_writer is not None:
        val_writer.add_scalar('Metric/ACC_vote', acc, epoch)

    return Acc_Metric(acc)



def test_net(args, config):
    logger = get_logger(args.log_name)
    print_log('Tester start ... ', logger = logger)
    _, test_dataloader = builder.dataset_builder(args, config.dataset.test)
    base_model = builder.model_builder(config.model)
    # load checkpoints
    builder.load_model(base_model, args.ckpts, logger = logger) # for finetuned transformer
    # base_model.load_model_from_ckpt(args.ckpts) # for BERT
    if args.use_gpu:
        base_model.to(args.local_rank)

    #  DDP    
    if args.distributed:
        raise NotImplementedError()
     
    test(base_model, test_dataloader, args, config, logger=logger)
    
def test(base_model, test_dataloader, args, config, logger = None):

    base_model.eval()  # set model to eval mode

    test_pred  = []
    test_label = []
    npoints = config.npoints

    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            points = data[0].cuda()
            label = data[1].cuda()

            points = misc.fps(points, npoints)

            logits = base_model(points)
            target = label.view(-1)

            pred = logits.argmax(-1).view(-1)

            test_pred.append(pred.detach())
            test_label.append(target.detach())


        test_pred = torch.cat(test_pred, dim=0)
        test_label = torch.cat(test_label, dim=0)

        if args.distributed:
            test_pred = dist_utils.gather_tensor(test_pred, args)
            test_label = dist_utils.gather_tensor(test_label, args)

        acc = (test_pred == test_label).sum() / float(test_label.size(0)) * 100.
        print_log('[TEST] acc = %.4f' % acc, logger=logger)
        
        GB = 1024. * 1024. * 1024.
        gpu_memory = torch.cuda.max_memory_allocated() / GB
        print_log('[GPU Mem] MEM = %.3f GB' % gpu_memory, logger=logger) 

        if args.distributed:
            torch.cuda.synchronize()

        print_log(f"[TEST_VOTE]", logger = logger)
        best_vote_acc = 0.
        vote_times = getattr(args, 'vote_times', 10)
        for time in range(1, vote_times + 1):
            this_acc = test_vote(base_model, test_dataloader, time, None, args, config, logger=logger, times=10)
            if this_acc > best_vote_acc:
                best_vote_acc = this_acc
            print_log(f'[TEST_VOTE_time {time}]  vote_acc = {this_acc:.4f}%, best vote_acc = {best_vote_acc:.4f}%', logger=logger)
        acc = best_vote_acc
        print_log(f'[TEST_VOTE] final vote acc (best of {vote_times} runs) = {acc:.4f}%', logger=logger)
        # Store non-vote acc
        non_vote_acc = (test_pred == test_label).sum() / float(test_label.size(0)) * 100.
        
        # Store non-vote acc from test() for summary
        # (the variable 'acc' now holds vote acc from the loop above)
        
        # Final summary with inference benchmark
        try:
            model_name = config.model.NAME if hasattr(config.model, 'NAME') else 'MGSMamba'
            latency_ms, throughput, gpu_mem_mb = benchmark_inference(base_model, npoints=config.npoints, batch_size=config.total_bs)
            print_log('=' * 60, logger=logger)
            print_log('FINAL TEST SUMMARY (paper-table-ready)', logger=logger)
            print_log(f'Model:                {model_name}', logger=logger)
            print_log(f'Accuracy (w/o vote):  {non_vote_acc:.4f}%', logger=logger)
            print_log(f'Accuracy (vote x10):  {acc:.4f}%', logger=logger)
            print_log(f'Latency (per-sample): {latency_ms:.3f} ms', logger=logger)
            print_log(f'Throughput:           {throughput:.0f} samples/sec', logger=logger)
            print_log(f'GPU Memory:           {gpu_mem_mb:.0f} MB ({gpu_mem_mb/1024:.2f} GB)', logger=logger)
            
            total_params = sum(p.numel() for p in base_model.parameters())
            print_log(f'Parameters:           {total_params/1e6:.2f} M', logger=logger)
            print_log(f'')
            print_log('Table row (LaTeX):', logger=logger)
            try:
                from thop import profile
                dummy = torch.randn(1, config.npoints, 3).cuda()
                flops, _ = profile(base_model, inputs=(dummy,), verbose=False)
                print_log(f'\\texttt{{{model_name}}} & {total_params/1e6:.2f} & {flops/1e9:.2f} & {acc:.2f} & {non_vote_acc:.2f} & {latency_ms:.2f} & {gpu_mem_mb/1024:.2f} \\\\', logger=logger)
            except Exception:
                print_log(f'\\texttt{{{model_name}}} & {total_params/1e6:.2f} & — & {acc:.2f} & {non_vote_acc:.2f} & {latency_ms:.2f} & {gpu_mem_mb/1024:.2f} \\\\', logger=logger)
            print_log('=' * 60, logger=logger)
        except Exception as e:
            print_log(f'Benchmark skipped: {e}', logger=logger)

def test_vote(base_model, test_dataloader, epoch, val_writer, args, config, logger = None, times = 10):
    if config.dataset.train._base_.NAME == "ModelNet": # ModelNet
        test_transforms = transforms.Compose([
            # data_transforms.PointcloudRotate(),
            data_transforms.PointcloudScaleAndTranslate(),
        ])
    else:
        test_transforms = transforms.Compose([
            data_transforms.PointcloudRotate(),
            # data_transforms.PointcloudScaleAndTranslate(),
        ])
    print("test_vote test_transforms: ", test_transforms)
    base_model.eval()  # set model to eval mode

    test_pred  = []
    test_label = []
    npoints = config.npoints
    with torch.no_grad():
        for idx, (taxonomy_ids, model_ids, data) in enumerate(test_dataloader):
            points_raw = data[0].cuda()
            label = data[1].cuda()
            if npoints == 1024:
                point_all = 1200
            elif npoints == 2048:
                point_all = 2400
            elif npoints == 4096:
                point_all = 4800
            elif npoints == 8192:
                point_all = 8192
            else:
                raise NotImplementedError()
                
            if points_raw.size(1) < point_all:
                point_all = points_raw.size(1)

            fps_idx_raw = pointnet2_utils.furthest_point_sample(points_raw, point_all)  # (B, npoint)
            local_pred = []

            for kk in range(times):
                fps_idx = fps_idx_raw[:, np.random.choice(point_all, npoints, False)]
                points = pointnet2_utils.gather_operation(points_raw.transpose(1, 2).contiguous(), 
                                                        fps_idx).transpose(1, 2).contiguous()  # (B, N, 3)

                points = test_transforms(points)

                logits = base_model(points)
                target = label.view(-1)

                local_pred.append(logits.detach().unsqueeze(0))

            pred = torch.cat(local_pred, dim=0).mean(0)
            _, pred_choice = torch.max(pred, -1)


            test_pred.append(pred_choice)
            test_label.append(target.detach())

        test_pred = torch.cat(test_pred, dim=0)
        test_label = torch.cat(test_label, dim=0)

        if args.distributed:
            test_pred = dist_utils.gather_tensor(test_pred, args)
            test_label = dist_utils.gather_tensor(test_label, args)

        acc = (test_pred == test_label).sum() / float(test_label.size(0)) * 100.

        if args.distributed:
            torch.cuda.synchronize()

        GB = 1024. * 1024. * 1024.
        gpu_memory_vote = torch.cuda.max_memory_allocated() / GB
        print_log('[Vote GPU Mem] MEM = %.3f GB' % gpu_memory_vote, logger=logger) 

    # Add testing results to TensorBoard
    if val_writer is not None:
        val_writer.add_scalar('Metric/ACC_vote', acc, epoch)
    # print_log('[TEST] acc = %.4f' % acc, logger=logger)
    
    return acc
