import os
import time
import copy
import pickle
import psutil
import numpy as np
import torch
import dnnlib
from dnnlib import EasyDict
from torch_utils import misc
from torch_utils.ops import conv2d_gradfix
from torch_utils.ops import grid_sample_gradfix
from torch_utils.logger import CustomLogger
import wandb
import load_network
from metrics import metric_main
from training.training_utils import save_image_grid, setup_snapshot_image_grid


def training_loop(
        run_dir='.',                # Output directory.
        training_set_kwargs={},     # Options for training set.
        data_loader_kwargs={},      # Options for torch.utils.data.DataLoader.
        G_kwargs={},                # Options for generator network.
        D_kwargs={},                # Options for discriminator network.
        G_opt_kwargs={},            # Options for generator optimizer.
        D_opt_kwargs={},            # Options for discriminator optimizer.
        loss_kwargs={},             # Options for loss function.
        metrics=[],                 # Metrics to evaluate during training.
        random_seed=0,              # Global random seed.
        num_gpus=1,                 # Number of GPUs participating in the training.
        rank=0,                     # Rank of the current process in [0, num_gpus[.
        batch_size=4,               # Total batch size for one training iteration. Can be larger than batch_gpu * num_gpus.
        batch_gpu=4,                # Number of samples processed at a time by one GPU.
        ema_kimg=10,                # Half-life of the exponential moving average (EMA) of generator weights.
        ema_rampup=0.05,            # EMA ramp-up coefficient. None = no rampup.
        G_reg_interval=None,        # How often to perform regularization for G? None = disable lazy regularization.
        D_reg_interval=16,          # How often to perform regularization for D? None = disable lazy regularization.
        total_kimg=25000,           # Total length of the training, measured in thousands of real images.
        kimg_per_tick=4,            # Progress snapshot interval.
        image_snapshot_ticks=50,    # How often to save image snapshots? None = disable.
        network_snapshot_ticks=50,  # How often to save network snapshots? None = disable.
        resume_pkl=None,            # Network pickle to resume training from.
        resume_backup=None,
        resume_kimg=0,              # First kimg to report when resuming training.
        resume_tick=None,
        cudnn_benchmark=True,       # Enable torch.backends.cudnn.benchmark?
        abort_fn=None,              # Callback function for determining whether to abort training. Must return consistent results across ranks.
        progress_fn=None,           # Callback function for updating training progress. Called for all ranks.
        ddp=False,
        **kwargs
):
    kwargs = EasyDict(kwargs)

    master_process = rank == 0

    # Initialize.
    start_time = time.time()
    device = torch.device('cuda', rank)
    np.random.seed(random_seed * num_gpus + rank)
    torch.manual_seed(random_seed * num_gpus + rank)
    torch.backends.cudnn.benchmark = cudnn_benchmark  # Improves training speed.
    torch.backends.cuda.matmul.allow_tf32 = False  # Improves numerical accuracy.
    torch.backends.cudnn.allow_tf32 = False  # Improves numerical accuracy.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False  # Improves numerical accuracy.
    conv2d_gradfix.enabled = True  # Improves training speed.
    grid_sample_gradfix.enabled = False  # Avoids errors with the augmentation pipe.

    latest_checkpoints = [
        os.path.join(run_dir, 'network-snapshot-latest-a.pkl'),
        os.path.join(run_dir, 'network-snapshot-latest-b.pkl')
    ]
    cur_checkpoint_index = 0
    latest_kimg = 0

    # Load training set.
    if master_process:
        print('Loading training set...')
    training_set = dnnlib.util.construct_class_by_name(**training_set_kwargs)  # subclass of training.dataset.Dataset
    training_set_sampler = misc.InfiniteSampler(dataset=training_set, rank=rank, num_replicas=num_gpus, seed=random_seed)
    training_set_iterator = iter(torch.utils.data.DataLoader(dataset=training_set, sampler=training_set_sampler, batch_size=batch_size // num_gpus, **data_loader_kwargs))
    eval_training_set = dict(training_set_kwargs)
    eval_training_set["rand_background"] = False
    if master_process:
        print()
        print('Num images: ', len(training_set))
        print('Image shape:', training_set.image_shape)
        print('Label shape:', training_set.label_shape)
        print()

    # Construct networks.
    if master_process:
        print('Constructing networks...')
    common_kwargs = dict(c_dim=training_set.label_dim, img_resolution=training_set.resolution, img_channels=training_set.num_channels)
    G = dnnlib.util.construct_class_by_name(**G_kwargs, **common_kwargs).train().requires_grad_(False).to(device)
    G.register_buffer('dataset_label_std', torch.tensor(training_set.get_label_std()).to(device))
    D = dnnlib.util.construct_class_by_name(**D_kwargs, **common_kwargs).train().requires_grad_(False).to(device)
    G_ema = copy.deepcopy(G).eval()

    # Resume from existing pickle.0
    try:
        if (resume_pkl is not None) and master_process:
            print(f'Resuming from "{resume_pkl}"')
            with dnnlib.util.open_url(resume_pkl) as f:
                resume_data = load_network.load_network_pkl(f)
            for name, module in [('G', G), ('D', D), ('G_ema', G_ema)]:
                misc.copy_params_and_buffers(resume_data[name], module, require_all=False)
    except Exception as e:
        print(e)
        if (resume_backup is not None) and master_process:
            print(f'Resuming from backup file "{resume_backup}"')
            with dnnlib.util.open_url(resume_backup) as f:
                resume_data = load_network.load_network_pkl(f)
            for name, module in [('G', G), ('D', D), ('G_ema', G_ema)]:
                misc.copy_params_and_buffers(resume_data[name], module, require_all=False)

    # Print network summary tables.
    if master_process:
        z = torch.rand([batch_gpu, G.z_dim], device=device)
        _, label = next(training_set_iterator)
        label = label.to(device)[:batch_gpu, ...]
        img = misc.print_module_summary(G, [z, label])
        misc.print_module_summary(D, [img, label])
        torch.cuda.empty_cache()

    # Distribute across GPUs.
    if master_process:
        print(f'Distributing across {num_gpus} GPUs...')
    for module in [G, D, G_ema]:
        if module is not None:
            for param in misc.params_and_buffers(module):
                if param.numel() > 0 and num_gpus > 1:
                    torch.distributed.broadcast(param, src=0)

    # Setup training phases.
    if master_process:
        print('Setting up training phases...')
    loss = dnnlib.util.construct_class_by_name(device=device, G=G, D=D, **loss_kwargs)  # subclass of training.loss.Loss
    phases = []
    for name, module, opt_kwargs, reg_interval in [('G', G, G_opt_kwargs, G_reg_interval), ('D', D, D_opt_kwargs, D_reg_interval)]:
        if reg_interval is None:
            if name == "G":
                model_params = []
                xyz_params = []
                for n, p in module.named_parameters():
                    if "xyz" in n:
                        xyz_params.append(p)
                    else:
                        model_params.append(p)

                assert len(list(module.parameters())) == len(list(module.named_parameters())), "param: {} \t named_param:{}".format(
                    len(list(module.parameters())), len(list(module.named_parameters())))
                params_groups = []
                params_groups.append({"params": model_params})
                params_groups.append({"params": xyz_params, "lr": opt_kwargs["lr"] * 0.01})

                opt = dnnlib.util.construct_class_by_name(params_groups, **opt_kwargs)  # subclass of torch.optim.Optimizer
            else:
                opt = dnnlib.util.construct_class_by_name(params=module.parameters(), **opt_kwargs)  # subclass of torch.optim.Optimizer

            phases += [dnnlib.EasyDict(name=name + 'both', module=module, opt=opt, interval=1)]

        else:  # Lazy regularization.
            mb_ratio = reg_interval / (reg_interval + 1)
            opt_kwargs = dnnlib.EasyDict(opt_kwargs)
            opt_kwargs.lr = opt_kwargs.lr * mb_ratio
            opt_kwargs.betas = [beta ** mb_ratio for beta in opt_kwargs.betas]

            if name == "G":
                model_params = []
                xyz_params = []
                for n, p in module.named_parameters():
                    if "xyz" in n:
                        xyz_params.append(p)
                    else:
                        model_params.append(p)

                assert len(list(module.parameters())) == len(list(module.named_parameters())), "param: {} \t named_param:{}".format(
                    len(list(module.parameters())), len(list(module.named_parameters())))
                params_groups = []
                params_groups.append({"params": model_params})
                params_groups.append({"params": xyz_params, "lr": opt_kwargs["lr"] * 0.01})

                opt = dnnlib.util.construct_class_by_name(params_groups, **opt_kwargs)  # subclass of torch.optim.Optimizer
            else:
                opt = dnnlib.util.construct_class_by_name(module.parameters(), **opt_kwargs)  # subclass of torch.optim.Optimizer
            phases += [dnnlib.EasyDict(name=name + 'main', module=module, opt=opt, interval=1)]
            phases += [dnnlib.EasyDict(name=name + 'reg', module=module, opt=opt, interval=reg_interval)]

    for phase in phases:
        phase.start_event = None
        phase.end_event = None
        if master_process:
            phase.start_event = torch.cuda.Event(enable_timing=True)
            phase.end_event = torch.cuda.Event(enable_timing=True)

    if (resume_pkl is not None) and (master_process):
        with dnnlib.util.open_url(resume_pkl) as f:
            resume_data = load_network.load_network_pkl(f)
        print("loading optimizer states")
        for phase in phases:
            phase.opt.load_state_dict(resume_data[f"{phase.name}_opt"])
            phase.interval = resume_data[f"{phase.name}_interval"]

    # Export sample images.
    grid_size = None
    grid_z = None
    grid_c = None
    if master_process:
        print('Exporting sample images...')
        gw = 6
        gh = 6
        grid_size, images, labels = setup_snapshot_image_grid(training_set=training_set, gw=gw, gh=gh)
        save_image_grid(images, os.path.join(run_dir, 'reals.png'), drange=[0, 255], grid_size=grid_size)
        grid_z = torch.randn([gw, G.z_dim], device=device)[None, :, :].tile([gh, 1, 1])
        grid_z = grid_z.reshape([gw * gh, G.z_dim])
        grid_c = torch.from_numpy(labels).to(device)

        grid_c = grid_c[:gw, ...][None, :, :].tile([gh, 1, 1])
        grid_c = grid_c.reshape([gw * gh, -1])

        # first row all together
        grid_c[:gw, 25] = 0
        grid_c[:gw, 26] = 1 # activate glasses
        grid_c[gw:gw*2, 25] = 1 # only head
        grid_c[gw*2:gw*3, 25] = 2 # only glasses
        grid_c[gw*2:gw*3, 26] = 1 # activate glasses
        grid_c[gw*3:gw*4, 25] = 3 # only hair
        grid_c[gw*4:gw*5, 25] = 4 # only rest
        grid_z[gw*5:gw*6, 512:512+512] = torch.roll(grid_z[gw*5:gw*6, 512:512+512], 1, dims=0)

        grid_z = grid_z.split(batch_gpu)
        grid_c = grid_c.split(batch_gpu)

    # Initialize logs.
    stats_metrics = {}
    logger = CustomLogger()
    wandb_logger = None

    wandb_run_name = run_dir.split("/")[-1]
    if master_process:
        config = dict(
            training_set_kwargs=training_set_kwargs,
            data_loader_kwargs=data_loader_kwargs,
            G_kwargs=G_kwargs,
            D_kwargs=D_kwargs,
            G_opt_kwargs=G_opt_kwargs,
            D_opt_kwargs=D_opt_kwargs,
            loss_kwargs=loss_kwargs,
            rundir=os.getcwd(),
        )
        if kwargs.AutoResume is not None and kwargs.auto_resume_details:
            print("WANDB CONTINUE")
            wandb.init(
                project="Cond CGS GAN",
                name=kwargs.wandb_run_name,
                dir=run_dir,
                id=kwargs.wandb_runid,
                resume='allow',
                config=config
            )
        else:
            print('Initializing logs...', rank)
        wandb_logger = wandb.init(project="Cond CGS GAN", dir=run_dir, name=wandb_run_name, config=config)

    # Train.
    if master_process:
        print(f'Training for {total_kimg} kimg...')
        print()
    cur_nimg = resume_kimg * 1000
    if resume_tick is not None:
        cur_tick = resume_tick
    else:
        cur_tick = 0
    tick_start_nimg = cur_nimg
    tick_start_time = time.time()
    maintenance_time = tick_start_time - start_time
    batch_idx = 0
    if progress_fn is not None:
        progress_fn(0, total_kimg)

    while True:
        tick_iteration = not (cur_nimg + batch_size < tick_start_nimg + kimg_per_tick * 1000)

        # Fetch training data.
        with torch.autograd.profiler.record_function('data_fetch'):
            phase_real_img, phase_real_c = next(training_set_iterator)
            phase_real_img = (phase_real_img.to(device).to(torch.float32) / 127.5 - 1).split(batch_gpu)
            phase_real_c = phase_real_c.to(device).split(batch_gpu)
            all_gen_z = torch.randn([len(phases) * batch_size, G.z_dim], device=device)
            all_gen_z = [phase_gen_z.split(batch_gpu) for phase_gen_z in all_gen_z.split(batch_size)]
            all_gen_c = [training_set.get_label(np.random.randint(len(training_set))) for _ in range(len(phases) * batch_size)]
            all_gen_c = torch.from_numpy(np.stack(all_gen_c)).pin_memory().to(device)
            all_gen_c = [phase_gen_c.split(batch_gpu) for phase_gen_c in all_gen_c.split(batch_size)]

        # Execute training phases.
        for phase, phase_gen_z, phase_gen_c in zip(phases, all_gen_z, all_gen_c):
            if batch_idx % phase.interval != 0:
                continue
            if phase.start_event is not None:
                phase.start_event.record(torch.cuda.current_stream(device))

            # Accumulate gradients.
            phase.opt.zero_grad(set_to_none=True)
            phase.module.requires_grad_(True)
            for real_img, real_c, gen_z, gen_c in zip(phase_real_img, phase_real_c, phase_gen_z, phase_gen_c):
                loss.accumulate_gradients(phase=phase.name, real_img=real_img, real_c=real_c, gen_z=gen_z, gen_c=gen_c, gain=phase.interval, cur_nimg=cur_nimg,
                                          logger=logger, tick_iteration=tick_iteration)
            phase.module.requires_grad_(False)

            # Update weights.
            with torch.autograd.profiler.record_function(phase.name + '_opt'):
                params = [param for param in phase.module.parameters() if param.numel() > 0 and param.grad is not None]
                if len(params) > 0:
                    flat = torch.cat([param.grad.flatten() for param in params])
                    if num_gpus > 1:
                        torch.distributed.all_reduce(flat)
                        flat /= num_gpus
                    misc.nan_to_num(flat, nan=0, posinf=1e5, neginf=-1e5, out=flat)
                    grads = flat.split([param.numel() for param in params])
                    for param, grad in zip(params, grads):
                        param.grad = grad.reshape(param.shape)
                phase.opt.step()

            # Phase done.
            if phase.end_event is not None:
                phase.end_event.record(torch.cuda.current_stream(device))

        # Update G_ema.
        with torch.autograd.profiler.record_function('Gema'):
            ema_nimg = ema_kimg * 1000
            if ema_rampup is not None:
                ema_nimg = min(ema_nimg, cur_nimg * ema_rampup)
            ema_beta = 0.5 ** (batch_size / max(ema_nimg, 1e-8))

            for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                p_ema.copy_(p.lerp(p_ema, ema_beta))
            for b_ema, b in zip(G_ema.buffers(), G.buffers()):
                b_ema.copy_(b)

            G_ema.resolution = G.resolution
            G_ema.rendering_kwargs = G.rendering_kwargs.copy()

        # Update state.
        cur_nimg += batch_size
        batch_idx += 1

        # Check for termination request and handle it safely
        termination_requested = (kwargs.AutoResume is not None) and kwargs.AutoResume.termination_requested()
        if ddp:
            # if some rank detects termination, SUM becomes > 0 and all ranks will terminate in sync
            flag_tensor = torch.tensor(1 if termination_requested else 0, device=device)
            torch.distributed.all_reduce(flag_tensor, op=torch.distributed.ReduceOp.SUM)
            terminate_flag = flag_tensor.item() > 0
        else:
            terminate_flag = termination_requested

        if terminate_flag and master_process:
            print("Termination request found!", flush=True)

            progress = f"{int(cur_nimg / 1000)} / {total_kimg}"
            kwargs.AutoResume.request_resume(
                user_dict={
                    "BACKUP_RESUME_FILE": latest_checkpoints[(cur_checkpoint_index + 1) % 2],
                    "RESUME_FILE": latest_checkpoints[cur_checkpoint_index],
                    "WANDB_RUNID": wandb.run.id,
                    "WANDB_RUNNAME": wandb_run_name,
                    "CUR_NIMG": str(latest_kimg),
                    "RESUME_TICK": str(cur_tick),
                },
                message=progress
            )
        # ensure everyone waits until rank0 is done, then exit together
        if ddp and terminate_flag:
            torch.distributed.barrier()
            print(f"[rank {rank}] exiting due to termination flag", flush=True)

        # termination conditions
        if terminate_flag:
            print("Terminating training loop", terminate_flag)
            break

        # Perform maintenance tasks once per tick.
        done = (cur_nimg >= total_kimg * 1000)
        if (not done) and (cur_tick != 0) and (cur_nimg < tick_start_nimg + kimg_per_tick * 1000):
            continue
            # everything after this line is performed once per tick

        # Print status line, accumulating the same information in training_stats.
        tick_end_time = time.time()
        fields = []
        fields += [f"tick {cur_tick:<5d}"]
        fields += [f"kimg {cur_nimg / 1e3:<8.1f}"]
        fields += [f"time {dnnlib.util.format_time(tick_end_time - start_time):<12s}"]
        fields += [f"sec/tick {tick_end_time - tick_start_time:<7.1f}"]
        fields += [f"sec/kimg {(tick_end_time - tick_start_time) / (cur_nimg - tick_start_nimg) * 1e3:<7.2f}"]
        fields += [f"maintenance {maintenance_time:<6.1f}"]
        fields += [f"cpumem {psutil.Process(os.getpid()).memory_info().rss / 2 ** 30:<6.2f}"]
        fields += [f"gpumem {torch.cuda.max_memory_allocated(device) / 2 ** 30:<6.2f}"]
        fields += [f"reserved {torch.cuda.max_memory_reserved(device) / 2 ** 30:<6.2f}"]
        torch.cuda.reset_peak_memory_stats()
        hours = (tick_end_time - start_time) / (60 * 60)
        logger.add("Timing", "total_hours", hours)
        logger.add("Timing", "total_days", hours / 24)

        if master_process:
            print(' '.join(fields))

        # Check for abort.
        if (not done) and (abort_fn is not None) and abort_fn():
            done = True
            if master_process:
                print()
                print('Aborting...')

        # Save image snapshot.
        if master_process and (done or cur_tick % image_snapshot_ticks == 0):
            if cur_nimg // 1000 > 500:
                image_snapshot_ticks = 50
            if cur_nimg // 1000 > 1000:
                image_snapshot_ticks = 100
            if cur_nimg // 1000 > 5000:
                image_snapshot_ticks = 250
            out = [G_ema(z=z, c=c, noise_mode='const', random_bg=False)["image"] for z, c in zip(grid_z, grid_c)]
            images = torch.cat(out).cpu().detach().numpy()
            torch.cuda.empty_cache()
            save_image_grid(
                images, os.path.join(run_dir, f'fakes{cur_nimg // 1000:06d}.png'), drange=[-1, 1],
                grid_size=grid_size, wandb_logger=wandb_logger
            )

            out = G(z=grid_z[0][0:1], c=grid_c[0][0:1], random_bg=False, use_ema_template=True)["image"]
            images = out.cpu().detach().numpy()
            img = np.asarray(images, dtype=np.float32)
            img = (img + 1) * (255 / 2)
            img = np.rint(img).clip(0, 255).astype(np.uint8)
            img = img[0].transpose(1, 2, 0)
            log_img = wandb.Image(img)
            wandb_logger.log({"ema_geometry": log_img})
            torch.cuda.empty_cache()

        # save snapshot for resume
        snapshot_data = None
        if done or cur_tick % 25 == 0:
            snapshot_data = dict(training_set_kwargs=dict(training_set_kwargs))
            for name, module in [('G', G), ('D', D), ('G_ema', G_ema)]:
                if module is not None:
                    if num_gpus > 1:
                        pass
                    module.load_state_dict(copy.deepcopy(module.state_dict()))

                snapshot_data[name] = module
                del module  # conserve memory
            for phase in phases:
                snapshot_data[f"{phase.name}_opt"] = phase.opt.state_dict()
                snapshot_data[f"{phase.name}_interval"] = phase.interval
                snapshot_data[f"{phase.name}_module"] = phase.module

            cur_checkpoint_index = (cur_checkpoint_index + 1) % 2
            latest_kimg = cur_nimg // 1000
            if master_process:
                with open(latest_checkpoints[cur_checkpoint_index], 'wb') as f:
                    pickle.dump(snapshot_data, f)
        del snapshot_data

        # Save network snapshot.
        snapshot_pkl = None
        snapshot_data = None
        if done or cur_tick % network_snapshot_ticks == 0 or cur_tick == 100:
            snapshot_data = dict(training_set_kwargs=dict(training_set_kwargs))
            for name, module in [('G', G), ('D', D), ('G_ema', G_ema)]:
                if module is not None:
                    if num_gpus > 1:
                        pass
                    module.load_state_dict(copy.deepcopy(module.state_dict()))

                snapshot_data[name] = module
                del module  # conserve memory
            for phase in phases:
                snapshot_data[f"{phase.name}_opt"] = phase.opt.state_dict()
                snapshot_data[f"{phase.name}_interval"] = phase.interval
                snapshot_data[f"{phase.name}_module"] = phase.module

            snapshot_pkl = os.path.join(run_dir, f'network-snapshot-{cur_nimg // 1000:06d}.pkl')
            if master_process:
                with open(snapshot_pkl, 'wb') as f:
                    pickle.dump(snapshot_data, f)

        # Evaluate metrics.
        if (snapshot_data is not None) and (len(metrics) > 0) and cur_tick > 0:
            if master_process:
                print(run_dir)
                print('Evaluating metrics...')
            for metric in metrics:
                result_dict = metric_main.calc_metric(metric=metric, G=G_ema, dataset_kwargs=eval_training_set, num_gpus=num_gpus, rank=rank, device=device)
                if master_process:
                    metric_main.report_metric(result_dict, run_dir=run_dir)
                stats_metrics.update(result_dict.results)
        del snapshot_data  # conserve memory

        # Collect statistics.
        for phase in phases:
            value = []
            if (phase.start_event is not None) and (phase.end_event is not None):
                phase.end_event.synchronize()
                value = phase.start_event.elapsed_time(phase.end_event)
            logger.add('Timing', phase.name, value)
        if master_process:
            wandb_logger.log(logger.content, step=cur_nimg)
            wandb_logger.log(stats_metrics, step=cur_nimg)
        logger.reset()

        if progress_fn is not None:
            progress_fn(cur_nimg // 1000, total_kimg)

        # Update state.
        cur_tick += 1
        tick_start_nimg = cur_nimg
        tick_start_time = time.time()
        maintenance_time = tick_start_time - tick_end_time
        if done:
            break

    # Done.
    if master_process:
        print()
        print('Exiting...')

# ----------------------------------------------------------------------------
