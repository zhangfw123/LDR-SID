import numpy as np
import torch
import torch.utils.data as data
import json
from pathlib import Path
from utils import catalog_fingerprint


class EmbDataset(data.Dataset):

    def __init__(self, data_path, item_ids_path=None):

        self.data_path = data_path
        path = Path(data_path)
        if path.suffix == '.npz':
            if item_ids_path is not None:
                raise ValueError('NPZ contains item IDs; omit --item_ids_path')
            with np.load(path, allow_pickle=False) as stored:
                if not {'embeddings', 'item_ids'} <= set(stored.files):
                    raise ValueError('NPZ must contain embeddings and item_ids arrays')
                self.embeddings = stored['embeddings'].copy()
                item_ids = stored['item_ids'].tolist()
        elif path.suffix == '.npy':
            self.embeddings = np.load(path, allow_pickle=False)
            item_ids = (json.loads(Path(item_ids_path).read_text(encoding='utf-8'))
                        if item_ids_path else None)
        else:
            raise ValueError('data_path must identify a .npy or .npz catalog')
        if self.embeddings.ndim != 2 or min(self.embeddings.shape) == 0:
            raise ValueError('Embeddings must be a nonempty item-by-coordinate matrix')
        if not np.issubdtype(self.embeddings.dtype, np.number) or np.iscomplexobj(self.embeddings):
            raise ValueError('Embeddings must contain real numeric values')
        self.embeddings = np.asarray(self.embeddings, dtype=np.float32)
        if not np.isfinite(self.embeddings).all():
            raise ValueError('Embeddings must contain only finite values')
        if item_ids is None:
            item_ids = [str(i) for i in range(len(self.embeddings))]
        if not isinstance(item_ids, list) or any(
            not isinstance(value, (str, int)) or isinstance(value, bool) for value in item_ids
        ):
            raise ValueError('Item IDs must be a one-dimensional list of strings or integers')
        self.item_ids = [str(value) for value in item_ids]
        if len(self.item_ids) != len(self.embeddings) or len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError('Item IDs must be unique and match the embedding row count')
        self.dim = self.embeddings.shape[-1]
        self.catalog_sha256 = catalog_fingerprint(self.embeddings, self.item_ids)

    def __getitem__(self, index):
        emb = self.embeddings[index]
        tensor_emb = torch.from_numpy(emb)
        return tensor_emb, index

    def __len__(self):
        return len(self.embeddings)
