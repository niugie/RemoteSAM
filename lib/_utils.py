from collections import OrderedDict
import json
import os
import sys
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel


def _resolve_bert_dir(ck_bert):
    """Resolve to a local directory that contains config.json, if possible."""
    candidates = []
    if ck_bert:
        candidates.append(ck_bert)
    env = os.environ.get("REMOTESAM_BERT", "").strip()
    if env:
        candidates.append(env)
    # lib/_utils.py -> repo root
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    candidates.append(os.path.join(root, "pretrained_weights", "bert-base-uncased"))
    cwd = os.getcwd()
    candidates.append(os.path.join(cwd, "pretrained_weights", "bert-base-uncased"))

    for path in candidates:
        cfg = os.path.join(path, "config.json")
        if os.path.isdir(path) and os.path.isfile(cfg):
            return os.path.abspath(path)
    return None


def _build_text_encoder(ck_bert):
    """Offline-friendly BERT init. Local config.json is enough; RemoteSAM ckpt fills weights."""
    local = _resolve_bert_dir(ck_bert)
    if local is None:
        raise FileNotFoundError(
            "找不到本地 BERT 目录（需含 config.json）。请放到 "
            "RemoteSAM-master/pretrained_weights/bert-base-uncased/ "
            "或设置环境变量 REMOTESAM_BERT。当前 ck_bert={!r}".format(ck_bert)
        )

    print("BERT local dir:", local)
    has_weights = any(
        os.path.isfile(os.path.join(local, name))
        for name in (
            "pytorch_model.bin",
            "model.safetensors",
            "flax_model.msgpack",
            "tf_model.h5",
        )
    )
    if has_weights:
        return BertModel.from_pretrained(local, local_files_only=True)

    with open(os.path.join(local, "config.json"), "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    config = BertConfig(**cfg_dict)
    return BertModel(config)


def load_weights(model, load_path):
    dict_trained = torch.load(load_path)['model']
    dict_new = model.state_dict().copy()
    for key in dict_new.keys():
        if key in dict_trained.keys():
            dict_new[key] = dict_trained[key]
    model.load_state_dict(dict_new)
    del dict_new
    del dict_trained
    torch.cuda.empty_cache()
    print('load weights from {}'.format(load_path))
    return model


class _LAVTSimpleDecode(nn.Module):
    def __init__(self, backbone, classifier):
        super(_LAVTSimpleDecode, self).__init__()
        self.backbone = backbone
        self.classifier = classifier

    def forward(self, x, l_feats, l_mask):
        input_shape = x.shape[-2:]
        features = self.backbone(x, l_feats, l_mask)
        x_c1, x_c2, x_c3, x_c4 = features

        x = self.classifier(x_c4, x_c3, x_c2, x_c1)
        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=True)

        return x


class LAVT(_LAVTSimpleDecode):
    pass


###############################################
# LAVT One: put BERT inside the overall model #
###############################################
class _LAVTOneSimpleDecode(nn.Module):
    def __init__(self, backbone, classifier, args):
        super(_LAVTOneSimpleDecode, self).__init__()
        self.backbone = backbone
        self.classifier = classifier
        self.text_encoder = _build_text_encoder(args.ck_bert)
        self.text_encoder.pooler = None

    def forward(self, x, text, l_mask):
        input_shape = x.shape[-2:]
        ### language inference ###
        l_feats = self.text_encoder(text, attention_mask=l_mask)[0]  # (6, 10, 768)
        l_feats = l_feats.permute(0, 2, 1)  # (B, 768, N_l)
        l_mask = l_mask.unsqueeze(dim=-1)  # (batch, N_l, 1)
        ##########################
        features = self.backbone(x, l_feats, l_mask)
        x_c1, x_c2, x_c3, x_c4  = features   # e.g. x_c1:[B, 128, 120, 120], x_c2:[B, 256, 60, 60], x_c3:[B, 512, 30, 30], x_c4:[B, 1024, 15, 15]
        x = self.classifier(x_c4, x_c3, x_c2, x_c1)
        x = F.interpolate(x, size=input_shape, mode='bilinear', align_corners=True)
        return x


class LAVTOne(_LAVTOneSimpleDecode):  #change
    pass
