import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import kmeans, sinkhorn_algorithm
import math
from numbers import Integral


class VectorQuantizer(nn.Module):

    def __init__(self, n_e, e_dim, mu = 0.25,
                 kmeans_init = False, kmeans_iters = 10,
                 sk_epsilon=0.003, sk_iters=50, kmeans_n_init=10,
                 kmeans_backend='kmeans', seed=42):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        if any(not isinstance(value, Integral) or isinstance(value, bool) or value < 1
               for value in (n_e, e_dim, kmeans_iters, sk_iters, kmeans_n_init)):
            raise ValueError("Quantizer dimensions and iteration counts must be positive integers")
        if any(not math.isfinite(value) or value < 0 for value in (mu, sk_epsilon)):
            raise ValueError("Commitment weight and Sinkhorn epsilon must be finite and nonnegative")
        if kmeans_backend not in {'kmeans', 'constrained'}:
            raise ValueError("kmeans_backend must be kmeans or constrained")
        self.mu = mu
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters
        self.kmeans_n_init = kmeans_n_init
        self.kmeans_backend = kmeans_backend
        self.seed = seed

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.register_buffer('_initialized', torch.tensor(not kmeans_init, dtype=torch.bool))
        if not kmeans_init:
            self.initted = True
            self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)
        else:
            self.initted = False
            self.embedding.weight.data.zero_()

    @property
    def initted(self):
        return bool(self._initialized.item())

    @initted.setter
    def initted(self, value):
        self._initialized.fill_(bool(value))

    def get_codebook(self):
        return self.embedding.weight

    def get_codebook_entry(self, indices, shape=None):
        # get quantized latent vectors
        z_q = self.embedding(indices)
        if shape is not None:
            z_q = z_q.view(shape)

        return z_q

    @staticmethod
    @torch.no_grad()
    def squared_distances(latent, weight):
        # Direct differences avoid cancellation when nearby vectors share a
        # large offset. Assignment is discrete, so no distance graph is needed.
        if latent.dtype in (torch.float16, torch.bfloat16):
            latent, weight = latent.float(), weight.float()
        return torch.cdist(
            latent, weight, p=2, compute_mode='donot_use_mm_for_euclid_dist'
        ).square()

    @torch.no_grad()
    def init_emb(self, data):
        if len(data) < self.n_e:
            raise ValueError("Catalog size must be at least the codebook size for KMeans")
        if not torch.isfinite(data).all():
            raise ValueError("KMeans requires finite catalog latents")
        if self.kmeans_backend == 'constrained':
            centers, _ = self.constrained_km(data, self.n_e)
        else:
            centers = kmeans(data, self.n_e, self.kmeans_iters,
                             n_init=self.kmeans_n_init, seed=self.seed)
        self.embedding.weight.data.copy_(centers)
        self.initted = True

    def constrained_km(self, data, n_clusters=10):
        from k_means_constrained import KMeansConstrained 
        x = data.cpu().detach().numpy()

        size_min = min(len(data) // (n_clusters * 2), 50) # 50 for the very first time, 10 the latter

        # Keep this explicitly selected backend feasible for small and large catalogs.
        size_max = max(size_min * 4, math.ceil(len(data) / n_clusters))
        clf = KMeansConstrained(n_clusters=n_clusters, size_min=size_min, size_max=size_max,
                                max_iter=self.kmeans_iters, n_init=self.kmeans_n_init,
                                random_state=self.seed, n_jobs=1, verbose=False)
        clf.fit(x)
        t_centers = torch.from_numpy(clf.cluster_centers_)
        t_labels = torch.from_numpy(clf.labels_).tolist()
        return t_centers, t_labels


    @staticmethod
    def center_distance_for_constraint(distances):
        # distances: B, K
        max_distance = distances.max()
        min_distance = distances.min()

        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        assert amplitude > 0
        centered_distances = (distances - middle) / amplitude
        return centered_distances
    
    @torch.no_grad()
    def vq_init(self, x, use_sk=False):
        latent = x.reshape(-1, self.e_dim)
        if not self.initted:
            raise RuntimeError("Initialize codebooks from the full warmed-up catalog before quantization")
        # Catalog latents may stay on CPU even when the model is on an accelerator.
        weight = self.embedding.weight.to(device=latent.device, dtype=latent.dtype)
        selected = []
        for batch in latent.split(8192):
            d = self.squared_distances(batch, weight)
            indices = torch.argmin(d, dim=-1)
            selected.append(F.embedding(indices, weight))
        return torch.cat(selected, dim=0).view(x.shape)

    def forward(self, x, label=None, idx=None, use_sk=True):
        # Flatten input
        latent = x.view(-1, self.e_dim)

        if not self.initted:
            raise RuntimeError("Initialize codebooks from the full warmed-up catalog before quantization")

        d = self.squared_distances(latent, self.embedding.weight)
        if not self.training or not use_sk or self.sk_epsilon <= 0:
            indices = torch.argmin(d, dim=-1)
        else:
            d = self.center_distance_for_constraint(d)
            Q = sinkhorn_algorithm(d, self.sk_epsilon, self.sk_iters)
            indices = torch.argmax(Q, dim=-1)

        x_q = self.embedding(indices).view(x.shape)

        # compute loss for embedding
        commitment_loss = F.mse_loss(x_q.detach(), x)
        codebook_loss = F.mse_loss(x_q, x.detach())

        loss = codebook_loss + self.mu * commitment_loss


        # Same straight-through gradient, with an exact codeword forward value.
        x_q = x_q.detach() + (x - x.detach())

        indices = indices.view(x.shape[:-1])

        return x_q, loss, indices


