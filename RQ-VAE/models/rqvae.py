import copy
import math
from numbers import Integral
import torch
from torch import nn
from torch.nn import functional as F
from .layers import MLPLayers
from .rq import ResidualVectorQuantizer
from .rep_reg import build_regularizer



class RQVAE(nn.Module):
    def __init__(self,
                 in_dim=768,
                 num_emb_list=None,
                 e_dim=32,
                 layers=None,
                 dropout_prob=0.0,
                 bn=False,
                 loss_type="mse",
                 quant_loss_weight=1.0,
                 kmeans_init=False,
                 kmeans_iters=10,
                 sk_epsilons= None,
                 sk_iters=50,
                 regularizer='none',
                 reg_weight=0.01,
                 reg_config=None,
                 commitment_weight=0.25,
                 kmeans_n_init=10,
                 kmeans_backend='kmeans',
                 seed=42,
        ):
        super(RQVAE, self).__init__()
        num_emb_list = [256] * 4 if num_emb_list is None else list(num_emb_list)
        layers = [2048, 1024, 512, 256, 128, 64] if layers is None else list(layers)
        sk_epsilons = [0.0] * (len(num_emb_list) - 1) + [0.003] if sk_epsilons is None else list(sk_epsilons)
        if not num_emb_list or any(not isinstance(value, Integral) or isinstance(value, bool) or value < 1
                                   for value in [in_dim, e_dim, *layers, *num_emb_list]):
            raise ValueError("Model dimensions and codebook sizes must be positive integers")
        if any(not math.isfinite(value) or value < 0 for value in (reg_weight, quant_loss_weight)):
            raise ValueError("Loss weights must be finite and nonnegative")
        if len(sk_epsilons) != len(num_emb_list) or any(value != 0 for value in sk_epsilons[:-1]):
            raise ValueError("Only the last residual level may use training-time Sinkhorn")

        self.in_dim = in_dim
        self.num_emb_list = num_emb_list
        self.e_dim = e_dim
        self.layers = layers
        self.dropout_prob = dropout_prob
        self.bn = bn
        self.loss_type = loss_type
        self.quant_loss_weight=quant_loss_weight
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilons = sk_epsilons
        self.sk_iters = sk_iters
        self.regularizer_name = str(regularizer).lower()
        self.reg_weight = reg_weight
        self.reg_config = dict(reg_config or {})
        if 'name' in self.reg_config:
            raise ValueError("Specify the regularizer name separately from reg_config")
        self.regularizer = build_regularizer({'name': self.regularizer_name, **self.reg_config})
        self.commitment_weight = commitment_weight
        self.kmeans_n_init = kmeans_n_init
        self.kmeans_backend = kmeans_backend
        self.seed = seed
        self._model_args = dict(
            in_dim=in_dim, num_emb_list=num_emb_list, e_dim=e_dim, layers=layers,
            dropout_prob=dropout_prob, bn=bn, loss_type=loss_type,
            quant_loss_weight=quant_loss_weight, kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters, sk_epsilons=sk_epsilons, sk_iters=sk_iters,
            regularizer=self.regularizer_name, reg_weight=reg_weight,
            reg_config=self.reg_config, commitment_weight=commitment_weight,
            kmeans_n_init=kmeans_n_init, kmeans_backend=kmeans_backend, seed=seed,
        )


        self.encode_layer_dims = [self.in_dim] + self.layers + [self.e_dim]
        self.encoder = MLPLayers(layers=self.encode_layer_dims,
                                 dropout=self.dropout_prob,bn=self.bn)

        self.rq = ResidualVectorQuantizer(num_emb_list, e_dim,
                                          kmeans_init = self.kmeans_init,
                                          kmeans_iters = self.kmeans_iters,
                                          sk_epsilons=self.sk_epsilons,
                                          sk_iters=self.sk_iters,
                                          commitment_weight=commitment_weight,
                                          kmeans_n_init=kmeans_n_init,
                                          kmeans_backend=kmeans_backend,
                                          seed=seed)

        self.decode_layer_dims = self.encode_layer_dims[::-1]
        self.decoder = MLPLayers(layers=self.decode_layer_dims,
                                       dropout=self.dropout_prob,bn=self.bn)

    def get_config(self):
        """Constructor arguments sufficient to reconstruct this model."""
        return copy.deepcopy(self._model_args)

    def continuous_forward(self, xs):
        """Continuous reconstruction for encoder/decoder warm-up."""
        z = self.encoder(xs)
        return self.decoder(z), z

    def forward(self, x, labels=None, use_sk=True):
        x = self.encoder(x)
        x_q, rq_loss, indices = self.rq(x,labels, use_sk=use_sk)
        out = self.decoder(x_q)

        # Distribution regularization acts on encoder latents, not the code sum.
        return out, rq_loss, indices, x
    
    @torch.no_grad()
    def vq_initialization(self,x, use_sk=False):
        self.rq.vq_ini(self.encoder(x))

    @torch.no_grad()
    def get_indices(self, xs, labels=None, use_sk=False):
        x_e = self.encoder(xs)
        _, _, indices = self.rq(x_e, labels, use_sk=use_sk)
        return indices

    def compute_loss(self, out, quant_loss, emb_idx=None, dense_out=None, xs=None, reg_weight=None):

        if self.loss_type == 'mse':
            loss_recon = F.mse_loss(out, xs, reduction='mean')
        elif self.loss_type == 'l1':
            loss_recon = F.l1_loss(out, xs, reduction='mean')
        else:
            raise ValueError('incompatible loss type')

        weight = self.reg_weight if reg_weight is None else reg_weight
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Regularization weight must be finite and nonnegative")
        if dense_out is None:
            if weight > 0 and self.regularizer_name != 'none':
                raise ValueError("Pass pre-quantization encoder latents as dense_out")
            loss_reg = out.sum() * 0
        elif weight == 0:
            # A zero-weight control must not consume random projection draws.
            loss_reg = dense_out.sum() * 0
        else:
            loss_reg = self.regularizer(dense_out)
        total_loss = loss_recon + self.quant_loss_weight * quant_loss + weight * loss_reg
        return total_loss, loss_reg, loss_recon, quant_loss
