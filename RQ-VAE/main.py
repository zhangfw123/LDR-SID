import argparse
import random
import torch
import numpy as np
import logging
from torch.utils.data import DataLoader

from datasets import EmbDataset
from models.rqvae import RQVAE
from trainer import  Trainer
import os

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="RQ-VAE with latent distribution regularization", allow_abbrev=False)

    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate')
    parser.add_argument('--epochs', type=int, default=2000, help='joint-training epochs, excluding warm-up')
    parser.add_argument('--warmup_epochs', type=int, default=200, help='continuous encoder/decoder warm-up epochs')
    parser.add_argument('--batch_size', type=int, default=8192, help='batch size')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--eval_step', type=int, default=10, help='joint-training evaluation interval')
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--learner', type=str, default="AdamW", help='optimizer')
    parser.add_argument("--data_path", type=str, required=True, help="Fixed content embeddings (.npy or .npz)")
    parser.add_argument('--item_ids_path', '--item_ids', dest='item_ids_path', help='Ordered item-ID JSON list for an NPY catalog; omitted means row IDs')

    parser.add_argument('--weight_decay', type=float, default=1e-4, help='l2 regularization weight')
    parser.add_argument("--dropout_prob", type=float, default=0.0, help="dropout ratio")
    parser.add_argument("--bn", action=argparse.BooleanOptionalAction, default=False, help="use batch normalization")
    parser.add_argument("--loss_type", type=str, default="mse", help="loss_type")
    parser.add_argument("--kmeans_init", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kmeans_iters", type=int, default=10, help="maximum KMeans iterations")
    parser.add_argument('--kmeans_n_init', type=int, default=10, help='number of KMeans restarts')
    parser.add_argument('--kmeans_backend', choices=['kmeans', 'constrained'], default='kmeans')
    parser.add_argument('--sk_epsilons', type=float, nargs='+', default=[0.0, 0.0, 0.0, 0.003], help="sinkhorn epsilons")
    parser.add_argument("--sk_iters", type=int, default=50, help="max sinkhorn iters")

    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda[:index], or mps")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--gradient_clip', type=float, default=0.0)

    parser.add_argument('--num_emb_list', type=int, nargs='+', default=[256,256,256,256], help='emb num of every vq')
    parser.add_argument('--e_dim', type=int, default=32, help='vq codebook embedding size')
    parser.add_argument('--quant_loss_weight', type=float, default=1.0, help='vq quantion loss weight')
    parser.add_argument('--commitment_weight', type=float, default=0.25)
    parser.add_argument('--regularizer', '--reg_type', dest='regularizer', choices=['none', 'sigreg', 'visreg'], default='sigreg')
    parser.add_argument('--reg_weight', type=float, default=0.01)
    parser.add_argument('--reg_schedule', choices=['constant', 'linear'], default='constant')
    parser.add_argument('--num_projections', type=int, default=256)
    parser.add_argument('--sig_sigma', type=float, default=1.0)
    parser.add_argument('--sig_integration_limit', type=float, default=3.0)
    parser.add_argument('--sig_integration_points', type=int, default=17)
    parser.add_argument('--vis_scale_weight', type=float, default=1.0)
    parser.add_argument('--vis_shape_weight', type=float, default=1.0)
    parser.add_argument('--vis_center_weight', type=float, default=1.0)
    parser.add_argument('--vis_epsilon', type=float, default=1e-4)
   
    parser.add_argument('--layers', type=int, nargs='+', default=[2048,1024,512,256,128,64], help='hidden sizes of every layer')

    parser.add_argument("--ckpt_dir", type=str, default="../checkpoint", help="output directory for model")

    return parser.parse_args(argv)


def build_model_kwargs(args, in_dim):
    """Construct the model through the original RQVAE entry point."""
    reg_config = {'num_projections': args.num_projections}
    if args.regularizer == 'sigreg':
        reg_config.update(sigma=args.sig_sigma, integration_limit=args.sig_integration_limit,
                          integration_points=args.sig_integration_points)
    elif args.regularizer == 'visreg':
        reg_config.update(scale_weight=args.vis_scale_weight, shape_weight=args.vis_shape_weight,
                          center_weight=args.vis_center_weight, epsilon=args.vis_epsilon)
    else:
        reg_config = {}
    return dict(in_dim=in_dim, num_emb_list=args.num_emb_list, e_dim=args.e_dim,
                layers=args.layers, dropout_prob=args.dropout_prob, bn=args.bn,
                loss_type=args.loss_type, quant_loss_weight=args.quant_loss_weight,
                commitment_weight=args.commitment_weight, kmeans_init=args.kmeans_init,
                kmeans_iters=args.kmeans_iters, kmeans_n_init=args.kmeans_n_init,
                kmeans_backend=args.kmeans_backend, sk_epsilons=args.sk_epsilons,
                sk_iters=args.sk_iters, regularizer=args.regularizer,
                reg_weight=args.reg_weight, reg_config=reg_config, seed=args.seed)


if __name__ == '__main__':
    args = parse_args()
    """fix the random seed"""
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.threads < 1:
        raise ValueError('threads must be positive')
    torch.set_num_threads(args.threads)
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS was requested but is unavailable')
    logging.basicConfig(level=logging.INFO)

    """build dataset"""
    data = EmbDataset(args.data_path, args.item_ids_path)
    model = RQVAE(**build_model_kwargs(args, data.dim))
    print(model)
    data_loader = DataLoader(data,num_workers=args.num_workers,
                             batch_size=args.batch_size, shuffle=True,
                             pin_memory=args.device.startswith('cuda'),
                             generator=torch.Generator().manual_seed(seed))

    trainer = Trainer(args,model)
    best_loss, best_collision_rate = trainer.fit(data_loader)

    print("Best Loss",best_loss)
    print("Best Collision Rate", best_collision_rate)




