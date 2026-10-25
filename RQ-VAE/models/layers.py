import torch
import torch.nn as nn
import math
from torch.nn.init import xavier_normal_
from sklearn.cluster import KMeans


class MLPLayers(nn.Module):

    def __init__(
        self, layers, dropout=0.0, activation="relu", bn=False
    ):
        super(MLPLayers, self).__init__()
        self.layers = layers
        self.dropout = dropout
        self.activation = activation
        self.use_bn = bn

        mlp_modules = []
        for idx, (input_size, output_size) in enumerate(
            zip(self.layers[:-1], self.layers[1:])
        ):
            mlp_modules.append(nn.Dropout(p=self.dropout))
            mlp_modules.append(nn.Linear(input_size, output_size))
            if self.use_bn:
                mlp_modules.append(nn.BatchNorm1d(num_features=output_size))
            activation_func = activation_layer(self.activation, output_size)
            if activation_func is not None and idx != (len(self.layers)-2):
                mlp_modules.append(activation_func)

        self.mlp_layers = nn.Sequential(*mlp_modules)
        self.apply(self.init_weights)

    def init_weights(self, module):
        # We just initialize the module with normal distribution as the paper said
        if isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                module.bias.data.fill_(0.0)

    def forward(self, input_feature):
        return self.mlp_layers(input_feature)

def activation_layer(activation_name="relu", emb_dim=None):

    if activation_name is None:
        activation = None
    elif isinstance(activation_name, str):
        if activation_name.lower() == "sigmoid":
            activation = nn.Sigmoid()
        elif activation_name.lower() == "tanh":
            activation = nn.Tanh()
        elif activation_name.lower() == "relu":
            activation = nn.ReLU()
        elif activation_name.lower() == "leakyrelu":
            activation = nn.LeakyReLU()
        elif activation_name.lower() == "none":
            activation = None
    elif issubclass(activation_name, nn.Module):
        activation = activation_name()
    else:
        raise NotImplementedError(
            "activation function {} is not implemented".format(activation_name)
        )

    return activation

def kmeans(
    samples,
    num_clusters,
    num_iters = 10,
    n_init = 10,
    seed = 42,
):
    B, dim, dtype, device = samples.shape[0], samples.shape[-1], samples.dtype, samples.device
    x = samples.cpu().detach().numpy()

    if B < num_clusters:
        raise ValueError("Catalog size must be at least the codebook size for KMeans")
    if not torch.isfinite(samples).all():
        raise ValueError("KMeans requires finite catalog latents")
    cluster = KMeans(n_clusters=num_clusters, max_iter=num_iters,
                     n_init=n_init, random_state=seed).fit(x)

    centers = cluster.cluster_centers_
    tensor_centers = torch.from_numpy(centers).to(device=device, dtype=dtype)

    return tensor_centers


@torch.no_grad()
def sinkhorn_algorithm(distances, epsilon, sinkhorn_iterations):
    if not math.isfinite(epsilon) or epsilon <= 0 or sinkhorn_iterations < 1:
        raise ValueError("Sinkhorn requires finite positive epsilon and iterations")
    # Preserve the original sample-then-codeword normalization order, but
    # avoid exp(-cost / epsilon) overflow at the small training epsilon.
    log_Q = -distances / epsilon

    B = log_Q.shape[0] # number of samples to assign
    K = log_Q.shape[1] # how many centroids per block (usually set to 256)

    # make the matrix sums to 1
    log_Q -= torch.logsumexp(log_Q.flatten(), dim=0)
    for it in range(sinkhorn_iterations):

        # normalize each column: total weight per sample must be 1/B
        log_Q = log_Q - torch.logsumexp(log_Q, dim=1, keepdim=True) - math.log(B)

        # normalize each row: total weight per prototype must be 1/K
        log_Q = log_Q - torch.logsumexp(log_Q, dim=0, keepdim=True) - math.log(K)


    return (log_Q + math.log(B)).exp()
