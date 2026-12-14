import os
import logging
import time
import glob

import numpy as np
import pandas as pd
import math
import tqdm
import torch
import torch.utils.data as data

from models.diffusion import Model as Model_defult
from models.diffusion_guidence import Model as Model_guidance
from models.diffusion_guidence1 import HybridModel_CrossMask as Model_guidance1
from models.ema import EMAHelper
from functions import get_optimizer
from functions.losses import loss_registry, calculate_psnr
from datasets import data_transform, inverse_data_transform
from datasets.pmub import PMUB
from datasets.LDFDCT import LDFDCT
from datasets.BRATS import BRATS
from functions.ckpt_util import get_ckpt_path
from skimage.metrics import structural_similarity as ssim
import torchvision.utils as tvu
import torchvision
from PIL import Image
import lpips

def compute_rmae_np(pred, gt):
    """
    pred, gt : numpy array, range 0-255 (float32)
    RMAE = mean(|pred-gt| / max(gt))
    """
    pred = pred.astype(np.float32)
    gt = gt.astype(np.float32)
    
    mae = np.abs(pred - gt)
    max_val = np.max(gt)
    return np.mean(mae / (max_val + 1e-8))

# -------- LPIPS ----------
_lpips_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
lpips_fn = lpips.LPIPS(net='alex').to(_lpips_device)

def compute_lpips_numpy(pred, gt):
    # 输入 pred/gt 为 np.uint8 (H,W) 或 (H,W,1)
    if pred.ndim == 2:
        pred = np.stack([pred]*3, axis=0)
        gt = np.stack([gt]*3, axis=0)
    elif pred.ndim == 3 and pred.shape[0] != 3:
        pred = np.transpose(pred, (2,0,1))
        gt = np.transpose(gt, (2,0,1))

    pred_t = torch.tensor(pred/255.0).unsqueeze(0).float().to(_lpips_device)
    gt_t   = torch.tensor(gt/255.0).unsqueeze(0).float().to(_lpips_device)

    lp = lpips_fn(pred_t, gt_t).item()
    return lp
def torch2hwcuint8(x, clip=False):
    if clip:
        x = torch.clamp(x, -1, 1)
    x = (x + 1.0) / 2.0
    return x


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(x) + 1)
    def tanh(x):
        return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

    if beta_schedule == "quad":
        betas = (
            np.linspace(
                beta_start ** 0.5,
                beta_end ** 0.5,
                num_diffusion_timesteps,
                dtype=np.float64,
            )
            ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    elif beta_schedule =='alpha_cosine':
        s = 0.008
        timesteps = np.arange(0, num_diffusion_timesteps+1, dtype=np.float64)/num_diffusion_timesteps
        alphas_cumprod = np.cos((timesteps + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = np.clip(betas, a_min=None, a_max=0.999)
    elif beta_schedule == 'alpha_sigmoid':
        x = np.linspace(-6, 6, 1001)
        alphas_cumprod = sigmoid(x)
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = np.clip(betas, a_min=None, a_max=0.999)
    elif beta_schedule == 'alpha_linear':
        timesteps = np.arange(0, num_diffusion_timesteps+1, dtype=np.float64)/num_diffusion_timesteps
        alphas_cumprod = -timesteps+1
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = np.clip(betas, a_min=None, a_max=0.999)

    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


class Diffusion(object):
    def __init__(self, args, config, device=None):
        self.args = args
        self.config = config
        if device is None:
            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        self.device = device

        self.model_var_type = config.model.var_type
        ## 每一步的噪声比例 Beta
        betas = get_beta_schedule(
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
        )
        betas = self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = betas.shape[0]

        alphas = 1.0 - betas
        # 每一步的累积 α
        alphas_cumprod = alphas.cumprod(dim=0)
        # 每一步的累积 α 的前一个值，用于后验分布计算
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1).to(device), alphas_cumprod[:-1]], dim=0
        )
        # 后验分布中的方差
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        # 取对数后的方差，用于采样
        if self.model_var_type == "fixedlarge":
            self.logvar = betas.log()
        elif self.model_var_type == "fixedsmall":
            self.logvar = posterior_variance.clamp(min=1e-20).log()


    def sg_train(self):
        import wandb
        from torch.cuda.amp import GradScaler, autocast
        import torch.utils.checkpoint as checkpoint

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")  # 或 "medium"

        offline_dir = "/ai/data/project/0diffusion/Fast-DDPM-main/wandb"
        os.makedirs(offline_dir, exist_ok=True)

        args, config = self.args, self.config
        tb_logger = self.config.tb_logger

        # ================== 初始化 W&B ==================
        wandb.init(
            project="DIAS-Denoising",
            name=getattr(self.args, "exp"),
            config=config,
            mode="offline",
            dir=offline_dir
        )

        # ================== 数据集 ==================
        if self.args.dataset == 'LDFDCT':
            dataset = LDFDCT(config.data.train_dataroot, config.data.image_size, split='train')
            dataset_val = LDFDCT(config.data.val_dataroot, config.data.image_size, split='val')
            print('Start training your Fast-DDPM model on LDFDCT dataset.')
        elif self.args.dataset == 'MOTION':
            dataset = LDFDCT(config.data.train_dataroot, config.data.image_size, split='train')
            dataset_val = LDFDCT(config.data.val_dataroot, config.data.image_size, split='val')
            print('Start training your Fast-DDPM model on MOTION dataset.')
        elif self.args.dataset == 'BRATS':
            dataset = BRATS(config.data.train_dataroot, config.data.image_size, split='train')
            dataset_val = BRATS(config.data.val_dataroot, config.data.image_size, split='val')
            print('Start training your Fast-DDPM model on BRATS dataset.')

        print(f'Scheduler sampling type: {args.scheduler_type}. Number of time steps: {args.timesteps} / 1000.')

        train_loader = data.DataLoader(
            dataset, batch_size=config.training.batch_size,
            shuffle=True, num_workers=config.data.num_workers, pin_memory=True
        )
        val_loader = data.DataLoader(
            dataset_val, batch_size=config.training.batch_size,
            shuffle=False, num_workers=config.data.num_workers, pin_memory=True
        )

        # ================== 模型 ==================
        if args.name == 'defult':
                model = Model_defult(config).to(self.device)
        elif args.name == 'guidence':
            model = Model_guidance(config).to(self.device)
        elif args.name == 'guidence1':
            config.model = config.model_guidence
            model = Model_guidance1(config).to(self.device)

        # ================== 加载预训练模型 ==================
        # pretrained_path = getattr(config.training, "pretrained_path", None)
        # if config.training.pretrained and os.path.exists(pretrained_path):
        #     print(f"🔹 Loading pretrained weights from: {pretrained_path}")
        #     ckpt = torch.load(pretrained_path, map_location="cpu")
        #     model.load_state_dict(ckpt["model"])

        # 多卡包装
        model = torch.nn.DataParallel(model)

        optimizer = get_optimizer(config, model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500000, gamma=0.1)

        ema_helper = None
        if config.model.ema:
            ema_helper = EMAHelper(mu=config.model.ema_rate)
            ema_helper.register(model)

        scaler = torch.amp.GradScaler()  # ✅ AMP 梯度缩放器
        start_epoch, step = 0, 0

        drop_prob = 0.5  # mask dropout 概率
        use_checkpoint = False  # ✅ 是否启用梯度检查点

        if self.args.resume_training:
            states = torch.load(os.path.join(self.args.log_path, "ckpt.pth"))
            model.load_state_dict(states[0])

            states[1]["param_groups"][0]["eps"] = self.config.optim.eps
            optimizer.load_state_dict(states[1])
            start_epoch = states[2]
            step = states[3]
            # if self.config.model.ema:
            #     ema_helper.load_state_dict(states[4])

        # ================== 主训练循环 ==================
        for epoch in range(start_epoch, config.training.n_epochs):
            epoch_start = time.time()
            for i, x in enumerate(train_loader):
                n = x['FD'].size(0)
                model.train()
                step += 1

                x_img = x['LD'].to(self.device)
                x_gt = x['FD'].to(self.device)
                x_mask = x['GT'].to(self.device)

                # ======= mask-dropout =======
                use_mask = torch.rand(x_mask.size(0), device=self.device) > drop_prob
                x_mask_input = x_mask.clone()
                x_mask_input[~use_mask] = 1
                # ============================

                e = torch.randn_like(x_gt)
                b = self.betas

                # ======= 时间步 t =======
                if args.scheduler_type == 'uniform':
                    skip = self.num_timesteps // args.timesteps
                    t_intervals = torch.arange(-1, self.num_timesteps, skip)
                    t_intervals[0] = 0
                elif args.scheduler_type == 'non-uniform':
                    t_intervals = torch.tensor([0, 199, 399, 599, 699, 799, 849, 899, 949, 999])
                else:
                    raise Exception("Scheduler type must be 'uniform' or 'non-uniform'.")

                idx_1 = torch.randint(0, len(t_intervals), size=(n // 2 + 1,))
                idx_2 = len(t_intervals) - idx_1 - 1
                idx = torch.cat([idx_1, idx_2], dim=0)[:n]
                t = t_intervals[idx].to(self.device)

                # ================== 前向计算（混合精度） ==================
                optimizer.zero_grad(set_to_none=True)

                # if use_checkpoint:
                #     def forward_closure():
                #         return loss_registry[config.model.type](
                #             model, x_img, x_gt, x_mask_input, t, e, b, keepdim=False
                #         )
                #     total_loss = checkpoint.checkpoint(forward_closure)
                # else:
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    total_loss = loss_registry[config.model.type](
                        model, x_img, x_gt, x_mask_input, x_mask, t, e, b, keepdim=False
                    )

                # ================== 反向传播（AMP安全） ==================
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                # if ema_helper:
                #     ema_helper.update(model)

                # ================== 日志 ==================
                tb_logger.add_scalar("loss/total", total_loss.item(), global_step=step)
                tb_logger.add_scalar("lr", optimizer.param_groups[0]['lr'], global_step=step)
                wandb.log({
                    "loss/total": total_loss.item(),
                    "lr": optimizer.param_groups[0]['lr']
                }, step=step)

                if step % 50 == 0 or step == 1:
                    logging.info(f"step: {step}, total_loss: {total_loss.item():.6f}")

                # ================== 保存 checkpoint ==================
                if step % config.training.snapshot_freq == 0 or step == 1:
                    states = [model.state_dict(), optimizer.state_dict(), epoch, step]
                    # if ema_helper:
                    #     states.append(ema_helper.state_dict())
                    torch.save(states, os.path.join(args.log_path, f"ckpt_{step}.pth"))
                    logging.info(f"Saved {step} step checkpoint ")

            # 每轮结束保存
            states = [model.state_dict(), optimizer.state_dict(), epoch, step]
            # if ema_helper:
            #     states.append(ema_helper.state_dict())
            torch.save(states, os.path.join(args.log_path, "ckpt.pth"))
            logging.info(f"Saved {epoch} epoch checkpoint ")

            if (epoch + 1) % 1 == 0:
                logging.info(f"🔍 Running quick validation at epoch {epoch+1} ...")
                mean_val_loss = self.sg_validate_light(
                    model, val_loader,
                    max_batches=3,       # 验证最多 3 个 batch
                    t_val=50,            # 验证时间步
                    sample_per_batch=4   # 每个 batch 取 4 张图
                )
                tb_logger.add_scalar("val/loss_mean", mean_val_loss, global_step=step)
                wandb.log({"val/loss_mean": mean_val_loss}, step=step)
                logging.info(f"✅ Quick validation done | mean loss={mean_val_loss:.6f}")
            else:
                logging.info(f"⏩ Skip validation at epoch {epoch+1}")

            logging.info(f"Epoch {epoch+1} finished. Duration: {time.time()-epoch_start:.2f}s")

        wandb.finish()


    def sg_validate_light(self, model, val_loader, max_batches=3, t_val=50, sample_per_batch=4):
        """
        快速验证版：
        - 仅随机抽取前 max_batches 个 batch
        - 每个 batch 仅使用 sample_per_batch 个样本
        - 仅计算单个时间步 t_val 的 loss
        """
        config = self.config
        model.eval()
        val_loss_list = []
        b = self.betas

        with torch.no_grad():
            for batch_idx, sample in enumerate(val_loader):
                if batch_idx >= max_batches:
                    break

                x_img = sample['LD'].to(self.device)
                x_gt = sample['FD'].to(self.device)
                x_mask = sample['GT'].to(self.device)

                # 随机截取部分样本
                n = min(sample_per_batch, x_gt.shape[0])
                x_img = x_img[:n]
                x_gt = x_gt[:n]
                x_mask = x_mask[:n]
                x_mask_input = torch.ones_like(x_mask).to(self.device)

                e = torch.randn_like(x_gt)
                t_batch = torch.full((n,), t_val, device=self.device, dtype=torch.long)

                # 仅一个时间步
                loss = loss_registry[config.model.type](
                    model, x_img, x_gt, x_mask_input, x_mask, t_batch, e, b, keepdim=False
                )
                val_loss_list.append(loss.item())

        mean_loss = np.mean(val_loss_list) if val_loss_list else None
        return mean_loss

    def sg_validate(self, model, val_loader):
        """
        在验证集上计算每个 batch、每个 t 的 loss，并返回列表
        """
        config = self.config
        model.eval()
        val_loss_list = []  # 保存每个 batch 每个 t 的 loss

        with torch.no_grad():
            for batch_idx, sample in tqdm.tqdm(enumerate(val_loader), desc="Validating"):
                x_img = sample['LD'].to(self.device)
                x_gt = sample['FD'].to(self.device)
                x_mask = sample['GT'].to(self.device)
                x_mask_none = torch.ones_like(x_mask).to(self.device)

                n = x_gt.shape[0]
                e = torch.randn_like(x_gt)
                b = self.betas

                t_list = [20, 50, 100]  # 只在三个时间步验证
                for t in t_list:
                    t_batch = torch.full((n,), t, device=self.device, dtype=torch.long)
                    loss = loss_registry[config.model.type](
                        model, x_img, x_gt, x_mask_none, x_mask, t_batch, e, b, keepdim=False
                    )
                    # 将每个 batch 的 loss 记录为字典，包括 batch index 和 t
                    val_loss_list.append({
                        "batch_idx": batch_idx,
                        "t": t,
                        "loss": loss.item()
                    })

        return val_loss_list
    # Training original DDPM for tasks that have only one condition: image translation and CT denoising.
    def sg_ddpm_train(self):
        args, config = self.args, self.config
        tb_logger = self.config.tb_logger

        if self.args.dataset=='LDFDCT':
            # LDFDCT for CT image denoising
            dataset = LDFDCT(self.config.data.train_dataroot, self.config.data.image_size, split='train')
            print('Start training DDPM model on LDFDCT dataset.')
        elif self.args.dataset=='BRATS':
            # BRATS for brain image translation
            dataset = BRATS(self.config.data.train_dataroot, self.config.data.image_size, split='train')
            print('Start training DDPM model on BRATS dataset.')
            
        print('The number of involved time steps is {} out of 1000.'.format(self.args.timesteps))
        train_loader = data.DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.data.num_workers,
            pin_memory=True)

        model = Model(config)
        model = model.to(self.device)
        model = torch.nn.DataParallel(model)

        optimizer = get_optimizer(self.config, model.parameters())

        if self.config.model.ema:
            ema_helper = EMAHelper(mu=self.config.model.ema_rate)
            ema_helper.register(model)
        else:
            ema_helper = None

        start_epoch, step = 0, 0
        if self.args.resume_training:
            states = torch.load(os.path.join(self.args.log_path, "ckpt.pth"))
            model.load_state_dict(states[0])

            states[1]["param_groups"][0]["eps"] = self.config.optim.eps
            optimizer.load_state_dict(states[1])
            start_epoch = states[2]
            step = states[3]
            if self.config.model.ema:
                ema_helper.load_state_dict(states[4])

        for epoch in range(start_epoch, self.config.training.n_epochs):
            for i, x in enumerate(train_loader):
                n = x['LD'].size(0)
                model.train()
                step += 1

                x_img = x['LD'].to(self.device)
                x_gt = x['FD'].to(self.device)

                e = torch.randn_like(x_gt)
                b = self.betas

                t = torch.randint(
                    low=0, high=self.num_timesteps, size=(n // 2 + 1,)
                ).to(self.device)
                t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:n]

                loss = loss_registry[config.model.type](model, x_img, x_gt, t, e, b)

                tb_logger.add_scalar("loss", loss, global_step=step)

                logging.info(
                    f"step: {step}, loss: {loss.item()}"
                )

                optimizer.zero_grad()
                loss.backward()

                try:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.optim.grad_clip
                    )
                except Exception:
                    pass
                optimizer.step()

                if self.config.model.ema:
                    ema_helper.update(model)

                if step % self.config.training.snapshot_freq == 0 or step == 1:
                    states = [
                        model.state_dict(),
                        optimizer.state_dict(),
                        epoch,
                        step,
                    ]
                    if self.config.model.ema:
                        states.append(ema_helper.state_dict())

                    torch.save(
                        states,
                        os.path.join(self.args.log_path, "ckpt_{}.pth".format(step)),
                    )
    # Sampling for tasks that have only one condition: image translation and CT denoising.
    def sg_sample(self):
        args = self.args
        config = self.config
        ckpt_list = config.sampling.ckpt_id
        for ckpt_idx in ckpt_list:
            self.ckpt_idx = ckpt_idx
            # model = Model(self.config)
            if args.name == 'defult':
                model = Model_defult(config).to(self.device)
            elif args.name == 'guidence':
                model = Model_guidance(config).to(self.device)
            elif args.name == 'guidence1':
                config.model = config.model_guidence
                model = Model_guidance1(config).to(self.device)

            print('Start inference on model of {} steps'.format(ckpt_idx))

            if not self.args.use_pretrained:
                states = torch.load(
                    # os.path.join(
                    #     self.args.log_path, f"ckpt_{ckpt_idx}.pth"
                    # ),
                    os.path.join(
                        self.args.log_path, "ckpt_2200000.pth"
                    ),
                    map_location=self.config.device,
                )
                # ================== 模型 ==================
                

                model = model.to(self.device)
                model = torch.nn.DataParallel(model)
                model.load_state_dict(states[0], strict=True)

                # if self.config.model.ema:
                #     ema_helper = EMAHelper(mu=self.config.model.ema_rate)
                #     ema_helper.register(model)
                #     ema_helper.load_state_dict(states[-1])
                #     ema_helper.ema(model)
                # else:
                #     ema_helper = None
            else:
                # This used the pretrained DDPM model, see https://github.com/pesser/pytorch_diffusion
                if self.config.data.dataset == "CIFAR10":
                    name = "cifar10"
                elif self.config.data.dataset == "LSUN":
                    name = f"lsun_{self.config.data.category}"
                else:
                    raise ValueError
                ckpt = get_ckpt_path(f"ema_{name}")
                print("Loading checkpoint {}".format(ckpt))
                model.load_state_dict(torch.load(ckpt, map_location=self.device))
                model.to(self.device)
                model = torch.nn.DataParallel(model)

            model.eval()

            if self.args.fid:
                self.sg_sample_fid(model, metric='all')
            elif self.args.interpolation:
                self.sr_sample_interpolation(model)
            elif self.args.sequence:
                self.sample_sequence(model)
            else:
                raise NotImplementedError("Sample procedeure not defined")
    def sg_sample_fid(self, model, metric=None):
        """
        Args:
            model: 需要推理的模型
            metric: 'all' -> 计算 PSNR & SSIM
                    None  -> 只保存图像
        """
        config = self.config
        img_id = 0
        print(f"starting from image {img_id}")

        # ===== 数据集加载 =====
        if self.args.dataset == 'LDFDCT':
            sample_dataset = LDFDCT(self.config.data.sample_dataroot, 800, split='calculate')
            print('Start inference on LDFDCT dataset.')
        elif self.args.dataset == 'BRATS':
            sample_dataset = BRATS(self.config.data.sample_dataroot, self.config.data.image_size, split='calculate')
            print('Start inference on BRATS dataset.')
        elif self.args.dataset == 'MOTION':
            sample_dataset = LDFDCT(self.config.data.sample_dataroot, 800, split='calculate', metric=metric)

        print(f"The inference sample type is {self.args.sample_type}. "
            f"The scheduler sampling type is {self.args.scheduler_type}. "
            f"The number of involved time steps is {self.args.timesteps} out of 1000.")

        sample_loader = data.DataLoader(
            sample_dataset,
            batch_size=config.sampling_fid.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers
        )
        
        ##################
            #folder
        #################
        denoise_folder = os.path.join(self.args.log_path, f"{self.args.suffixes}")
        os.makedirs(denoise_folder, exist_ok=True)

        with torch.no_grad():
            psnr_in_list, psnr_out_list, psnr_all_list, ssim_list = [], [], [], []
            rmae_list, lpips_list = [], []
            time_list = []

            for batch_idx, sample in tqdm.tqdm(enumerate(sample_loader), desc="Generating samples"):
                n = sample['FD'].shape[0]
                x = torch.randn(
                    n,
                    config.data.channels,
                    sample['FD'].shape[2],
                    sample['FD'].shape[3],
                    device=self.device
                )
                x_img = sample['LD'].to(self.device)

                x_gt = sample['FD'].to(self.device)
                x_mask = sample['GT'].to(self.device)

                x_mask_ones = torch.ones_like(x_img).to(self.device)

                case_names = [os.path.splitext(os.path.basename(name))[0] for name in sample['case_name']]

                # ===== 推理 =====
                time_start = time.time()
                if self.args.name == "defult":
                    x_final = self.sg_sample_image(x, x_img, model)
                else:
                    x_final = self.sg_sample_image(x, x_img, model, x_mask_ones)
                time_end = time.time()

                # ===== 后处理 =====
                x_final = inverse_data_transform(config, x_final)
                x_np = (x_final.float().cpu().numpy() * 255).astype(np.uint8)

                if metric is not None:
                    x_gt = inverse_data_transform(config, x_gt)
                    x_gt_np = (x_gt.float().cpu().numpy() * 255).astype(np.uint8)
                    x_mask_np = (x_mask.float().cpu().numpy() > 0.5).astype(np.uint8)

                # ===== 每张图计算指标 =====
                for i in range(n):
                    original_filename = case_names[i]

                    if metric is not None:
                        gt = x_gt_np[i].squeeze().astype(np.float32)
                        pred = x_np[i].squeeze().astype(np.float32)
                        mask = x_mask_np[i].squeeze().astype(bool)

                        # 区域内外均方误差
                        mse_in = np.mean((gt[mask] - pred[mask]) ** 2) if np.any(mask) else 0
                        mse_out = np.mean((gt[~mask] - pred[~mask]) ** 2) if np.any(~mask) else 0
                        mse_all = np.mean((gt - pred) ** 2)

                        # PSNR计算函数
                        def psnr(mse, max_val=255.0):
                            return 20 * np.log10(max_val) - 10 * np.log10(mse) if mse > 0 else 100.0

                        psnr_in = psnr(mse_in)
                        psnr_out = psnr(mse_out)
                        psnr_all = psnr(mse_all)
                        ssim_temp = ssim(gt, pred, data_range=255)
                        rmae_val = compute_rmae_np(pred, gt)
                        lpips_val = compute_lpips_numpy(pred, gt)

                        psnr_in_list.append(psnr_in)
                        psnr_out_list.append(psnr_out)
                        psnr_all_list.append(psnr_all)
                        ssim_list.append(ssim_temp)
                        rmae_list.append(rmae_val)
                        lpips_list.append(lpips_val)

                        denoise_filename = (
                                f"{original_filename}_psnr{psnr_all:.2f}"
                                f"_in{psnr_in:.2f}_out{psnr_out:.2f}"
                                f"_ssim{ssim_temp:.4f}"
                                f"_rmae{rmae_val:.4f}"
                                f"_lpips{lpips_val:.4f}.png"
                            )
                    else:
                        denoise_filename = f"{original_filename}.png"

                    # 删除旧文件再保存
                    for old_file in glob.glob(os.path.join(denoise_folder, f"{original_filename}*.png")):
                        os.remove(old_file)
                    tvu.save_image(x_final[i], os.path.join(denoise_folder, denoise_filename))

                time_list.append(time_end - time_start)

                # ===== 日志输出 =====
                if metric is not None:
                    avg_in = np.mean(psnr_in_list[-n:])
                    avg_out = np.mean(psnr_out_list[-n:])
                    avg_all = np.mean(psnr_all_list[-n:])
                    avg_ssim = np.mean(ssim_list[-n:])
                    logging.info(
                        f'Batch {batch_idx}, Case {case_names[0]}: '
                        f'PSNR_all {avg_all:.4f}, PSNR_in {avg_in:.4f}, PSNR_out {avg_out:.4f}, '
                        f'SSIM {avg_ssim:.4f}, Time {time_end - time_start:.4f}s'
                    )
                else:
                    logging.info(f'Batch {batch_idx}, Case {case_names[0]}: Image saved, Time {time_end - time_start:.4f}s')

            # ===== 全局平均 =====
            if metric is not None:
                logging.info(
                    f'ckp_idx {self.ckpt_idx}, '
                    f'Average: PSNR_all {np.mean(psnr_all_list):.4f}, '
                    f'PSNR_in {np.mean(psnr_in_list):.4f}, '
                    f'PSNR_out {np.mean(psnr_out_list):.4f}, '
                    f'SSIM {np.mean(ssim_list):.4f}, '
                    f'RMAE {np.mean(rmae_list):.4f}, '
                    f'LPIPS {np.mean(lpips_list):.4f}, '
                    f'Time {np.mean(time_list):.4f}s'
                )

    def sg_sample_image(self, x, x_img, model, mask=None, last=True):
        try:
            skip = self.args.skip
        except Exception:
            skip = 1

        if self.args.sample_type == "generalized":
            if self.args.scheduler_type == 'uniform':
                skip = self.num_timesteps // self.args.timesteps
                seq = range(-1, self.num_timesteps, skip)
                seq = list(seq)
                seq[0] = 0
            elif self.args.scheduler_type == 'non-uniform':
                seq = [0, 199, 399, 599, 699, 799, 849, 899, 949, 999]

                if self.args.timesteps != 10:
                    num_1 = int(self.args.timesteps*0.4)
                    num_2 = int(self.args.timesteps*0.6)
                    stage_1 = np.linspace(0, 699, num_1+1)[:-1]
                    stage_2 = np.linspace(699, 999, num_2)
                    stage_1 = np.ceil(stage_1).astype(int)
                    stage_2 = np.ceil(stage_2).astype(int)
                    seq = np.concatenate((stage_1, stage_2))
            else:
                raise Exception("The scheduler type is either uniform or non-uniform.")
                
            from functions.denoising import generalized_steps, sr_generalized_steps, sg_generalized_steps

            xs = sg_generalized_steps(x, x_img, seq, model, self.betas, eta=self.args.eta, mask=mask)
            x = xs

        elif self.args.sample_type == "ddpm_noisy":
            skip = self.num_timesteps // self.args.timesteps
            seq = range(0, self.num_timesteps, skip)

            from functions.denoising import ddpm_steps, sr_ddpm_steps, sg_ddpm_steps

            x = sg_ddpm_steps(x, x_img, seq, model, self.betas)
        else:
            raise NotImplementedError
        if last:
            x = x[0][-1]
        return x


    def test(self):
        pass
