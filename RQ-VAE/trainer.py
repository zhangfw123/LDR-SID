import logging
import json
import numpy as np
import torch
import math
from pathlib import Path
from time import time
from torch import optim
from utils import ensure_dir, set_color
import os
from torch.utils.data import DataLoader

class Trainer(object):

    def __init__(self, args, model):
        self.args = args
        self.model = model
        self.logger = logging.getLogger()

        self.lr = args.lr
        self.learner = args.learner
        self.weight_decay = args.weight_decay
        self.epochs = args.epochs
        self.warmup_epochs = args.warmup_epochs
        if self.epochs < 1 or self.warmup_epochs < 1 or args.eval_step < 1:
            raise ValueError('Joint epochs, warm-up epochs, and eval_step must be positive')
        self.eval_step = min(args.eval_step, self.epochs)
        self.device = args.device
        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(self.device)
        self.ckpt_dir = args.ckpt_dir
        if Path(self.ckpt_dir).exists() and any(Path(self.ckpt_dir).iterdir()):
            raise FileExistsError('Checkpoint directory must be empty; use a new output directory')
        ensure_dir(self.ckpt_dir)
        self.reg_weight = 0.0 if args.regularizer == 'none' else args.reg_weight
        if not math.isfinite(self.reg_weight) or self.reg_weight < 0:
            raise ValueError('reg_weight must be finite and nonnegative')
        if args.reg_schedule not in ('constant', 'linear'):
            raise ValueError('reg_schedule must be constant or linear')
        if args.reg_schedule == 'linear' and self.epochs <= 1:
            raise ValueError('A linear regularization schedule requires at least two joint epochs')
        if not args.kmeans_init:
            raise ValueError('This pipeline requires warm-up followed by codebook initialization')
        if not math.isfinite(args.gradient_clip) or args.gradient_clip < 0:
            raise ValueError('gradient_clip must be finite and nonnegative')
        self.best_loss = np.inf
        self.best_collision_rate = np.inf
        self.best_loss_ckpt = "best_loss_model.pth"
        self.best_collision_ckpt = "best_collision_model.pth"
        self.model = self.model.to(self.device)
        self.optimizer = self._build_optimizer()
        self.trained_loss = {"total":[],"rqvae":[],"recon":[],"regularization":[]}
        self.valid_collision_rate = {"val":[]}
        self.history = []
        self.catalog_sha256 = None
        self.stage = 'warmup'


    def _build_optimizer(self):

        params = self.model.parameters()
        learner =  self.learner
        learning_rate = self.lr
        weight_decay = self.weight_decay

        if learner.lower() == "adam":
            optimizer = optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "sgd":
            optimizer = optim.SGD(params, lr=learning_rate, weight_decay=weight_decay)
        elif learner.lower() == "adagrad":
            optimizer = optim.Adagrad(
                params, lr=learning_rate, weight_decay=weight_decay
            )
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v):
                        state[k] = v.to(self.device)
        elif learner.lower() == "rmsprop":
            optimizer = optim.RMSprop(
                params, lr=learning_rate, weight_decay=weight_decay
            )
        elif learner.lower() == 'adamw':
            optimizer = optim.AdamW(
                params, lr=learning_rate, weight_decay=weight_decay
            )
        else:
            raise ValueError('Unrecognized optimizer: ' + learner)
        return optimizer
    def _check_nan(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss is not finite")

    @torch.no_grad()
    def vq_init(self, data):
        """Encode the full catalog in bounded batches after continuous warm-up."""
        self.model.eval()
        init_loader = DataLoader(data.dataset, num_workers=self.args.num_workers,
                                 batch_size=self.args.batch_size, shuffle=False,
                                 pin_memory=self.device.type == 'cuda')
        latents = []
        for batch, _ in init_loader:
            latents.append(self.model.encoder(batch.to(self.device)).cpu())
        self.model.rq.vq_ini(torch.cat(latents, dim=0))

    def _train_epoch(self, train_data, epoch_idx, stage='joint', reg_weight=None):

        self.model.train()

        total_loss = 0
        total_recon_loss = 0
        total_reg_loss = 0
        total_quant_loss = 0
        num_samples = 0
        weight = self.reg_weight if reg_weight is None else reg_weight
        for batch_idx, data in enumerate(train_data):
            data, emb_idx = data[0], data[1]
            data = data.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            if stage == 'warmup':
                out, dense_out = self.model.continuous_forward(data)
                rq_loss = out.new_zeros(())
            else:
                out, rq_loss, indices, dense_out = self.model(data, use_sk=True)
            loss, reg_loss, loss_recon, quant_loss = self.model.compute_loss(
                out, rq_loss, emb_idx, dense_out, xs=data, reg_weight=weight)
            self._check_nan(loss)
            loss.backward()
            if self.args.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.gradient_clip,
                                               error_if_nonfinite=True)
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in self.model.parameters()):
                raise FloatingPointError('Training gradients are not finite')
            self.optimizer.step()
            count = len(data)
            num_samples += count
            total_loss += loss.item() * count
            total_recon_loss += loss_recon.item() * count
            total_reg_loss += float(reg_loss.detach()) * count
            total_quant_loss += float(quant_loss.detach()) * count
        if num_samples == 0:
            raise ValueError('Training catalog must be nonempty')
        values = tuple(value / num_samples for value in
                       (total_loss, total_recon_loss, total_reg_loss, total_quant_loss))
        record = dict(stage=stage, epoch=epoch_idx + 1, regularization_weight=weight,
                      loss=values[0], reconstruction=values[1], regularization=values[2], quantization=values[3])
        self.history.append(record)
        with open(os.path.join(self.ckpt_dir, 'history.jsonl'), 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        if epoch_idx == 0 or (epoch_idx + 1) % max(1, self.args.log_every) == 0:
            self.logger.info(json.dumps(record))
        return values

    @torch.no_grad()
    def _valid_epoch(self, valid_data):

        self.model.eval()

        indices_set = set()

        num_sample = 0
        for batch_idx, data in enumerate(valid_data):

            data, emb_idx = data[0], data[1]
            num_sample += len(data)
            data = data.to(self.device)
            indices = self.model.get_indices(data, use_sk=False)
            indices = indices.view(-1,indices.shape[-1]).cpu().numpy()
            for index in indices:
                code = "-".join([str(int(_)) for _ in index])
                indices_set.add(code)

        if num_sample == 0:
            raise ValueError('Evaluation catalog must be nonempty')
        collision_rate = (num_sample - len(indices_set))/num_sample
        return collision_rate

    def _save_checkpoint(self, epoch, collision_rate=1, ckpt_file=None):

        ckpt_path = os.path.join(self.ckpt_dir,ckpt_file) if ckpt_file \
            else os.path.join(self.ckpt_dir, 'epoch_%d_collision_%.4f_model.pth' % (epoch, collision_rate))
        state = {
            "format": "distribution-rqvae-v1",
            "args": {key: value for key, value in vars(self.args).items()
                     if not key.endswith(('_path', '_dir'))},
            "model_args": self.model.get_config(),
            "catalog_sha256": self.catalog_sha256,
            "stage": self.stage,
            "epoch": epoch,
            "best_loss": self.best_loss,
            "best_collision_rate": self.best_collision_rate,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(state, ckpt_path)

        self.logger.info(
            set_color("Saving current", "blue") + f": {ckpt_path}"
        )

    def _generate_train_loss_output(self, epoch_idx, s_time, e_time, loss, recon_loss, reg_loss):
        train_loss_output = (
            set_color("epoch %d training", "green")
            + " ["
            + set_color("time", "blue")
            + ": %.2fs, "
        ) % (epoch_idx, e_time - s_time)
        train_loss_output += set_color("train loss", "blue") + ": %.4f" % loss
        train_loss_output +=", "
        train_loss_output += set_color("reconstruction loss", "blue") + ": %.4f" % recon_loss
        train_loss_output +=", "
        train_loss_output += set_color("regularization loss", "blue") + ": %.4f" % reg_loss
        return train_loss_output + "]"

    def fit(self, data):

        self.catalog_sha256 = data.dataset.catalog_sha256
        if len(data.dataset) < max(self.args.num_emb_list):
            raise ValueError('Catalog size must be at least every codebook size')
        self.stage = 'warmup'
        for epoch_idx in range(self.warmup_epochs):
            self._train_epoch(data, epoch_idx, stage='warmup', reg_weight=self.reg_weight)
        self._save_checkpoint(self.warmup_epochs, ckpt_file='warmup.pth')
        self.vq_init(data)
        self.stage = 'initialized'
        self._save_checkpoint(0, ckpt_file='initialized.pth')
        self.stage = 'joint'
        for epoch_idx in range(self.epochs):
            # train
            training_start_time = time()
            weight = self.reg_weight
            if self.args.reg_schedule == 'linear':
                weight *= 1.0 - 0.9 * epoch_idx / (self.epochs - 1)
            train_loss, train_recon_loss, reg_loss, quant_loss = self._train_epoch(
                data, epoch_idx, stage='joint', reg_weight=weight)

            training_end_time = time()
            train_loss_output = self._generate_train_loss_output(
                epoch_idx, training_start_time, training_end_time, train_loss, train_recon_loss, reg_loss
            )
            self.logger.info(train_loss_output)

            if train_loss < self.best_loss:
                self.best_loss = train_loss
                self._save_checkpoint(epoch=epoch_idx + 1,ckpt_file=self.best_loss_ckpt)

            # eval
            if (epoch_idx + 1) % self.eval_step == 0 or epoch_idx + 1 == self.epochs:
                valid_start_time = time()
                collision_rate = self._valid_epoch(data)

                if collision_rate < self.best_collision_rate:
                    self.best_collision_rate = collision_rate
                    self._save_checkpoint(epoch_idx + 1, collision_rate=collision_rate,
                                          ckpt_file=self.best_collision_ckpt)

                valid_end_time = time()
                valid_score_output = (
                    set_color("epoch %d evaluating", "green")
                    + " ["
                    + set_color("time", "blue")
                    + ": %.2fs, "
                    + set_color("collision_rate", "blue")
                    + ": %f]"
                ) % (epoch_idx, valid_end_time - valid_start_time, collision_rate)

                self.logger.info(valid_score_output)

                self.valid_collision_rate['val'].append(collision_rate)
        self._save_checkpoint(self.epochs, ckpt_file='last_model.pth')
        return self.best_loss, self.best_collision_rate




