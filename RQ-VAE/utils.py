
import datetime
import os
import hashlib
import json
import numpy as np


def ensure_dir(dir_path):

    os.makedirs(dir_path, exist_ok=True)


def catalog_fingerprint(embeddings, item_ids):
    """Identify the exact ordered catalog without storing machine-specific paths."""
    values = np.asarray(embeddings, dtype=np.float32, order='C')
    digest = hashlib.sha256(json.dumps(item_ids, ensure_ascii=False).encode('utf-8'))
    digest.update(str(tuple(values.shape)).encode('ascii'))
    digest.update(values.tobytes())
    return digest.hexdigest()

def set_color(log, color, highlight=True):
    color_set = ["black", "red", "green", "yellow", "blue", "pink", "cyan", "white"]
    try:
        index = color_set.index(color)
    except:
        index = len(color_set) - 1
    prev_log = "\033["
    if highlight:
        prev_log += "1;3"
    else:
        prev_log += "0;3"
    prev_log += str(index) + "m"
    return prev_log + log + "\033[0m"

def get_local_time():
    r"""Get current time

    Returns:
        str: current time
    """
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y_%H-%M-%S")

    return cur



