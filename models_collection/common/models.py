import os
import sys
import torch
import torch.nn as nn
from xception import xception
from utils import print_with_rank # already inside models_collection/common


# add project root to sys.path (optional safeguard)
sys.path.append(r"D:\Deepfake")

# Path to pretrained checkpoints
CKPT_DIR = r"D:\Deepfake\models_collection\ckpt"

CHECKPOINTS = {
    "xception": os.path.join(CKPT_DIR, "xception-b5690688.pth"),
    "resnet34": os.path.join(CKPT_DIR, "resnet34-333f7ec4.pth"),
    "efficientnet-b0": os.path.join(CKPT_DIR, "efficientnet-b0-355c32eb.pth"),
    "efficientnet-b1": os.path.join(CKPT_DIR, "efficientnet-b1-f1951068.pth"),
    "efficientnet-b3": os.path.join(CKPT_DIR, "efficientnet-b3-5fb5a3c3.pth"),
}


def model_entry(config):
    """
    Entry point for model creation.
    Expects config dict with keys: 'arch', 'num_classes'
    """
    arch = config.get('arch', 'xception')
    num_classes = config.get('num_classes', 2)
    pretrain_path = CHECKPOINTS.get(arch)
    return model_selection(arch, num_out_classes=num_classes, pretrain_path=pretrain_path)


def pretrain(model, state_dict):
    """
    Load weights from pretrained checkpoint into model (layer-wise copy).
    """
    own_state = model.state_dict()
    for name, param in state_dict.items():
        if name in own_state:
            if isinstance(param, torch.nn.Parameter):
                param = param.data
            try:
                own_state[name].copy_(param)
            except Exception:
                print_with_rank(
                    f"⚠️ While copying parameter {name}, "
                    f"model dim {own_state[name].size()} vs ckpt dim {param.size()}"
                )
                print_with_rank("Continuing pretraining with skipped layers.")


def return_pytorch04_xception(pretrain_path=None, **kwargs):
    """
    Load original Xception with pretraining support.
    """
    model = xception(num_classes=2)
    if pretrain_path is not None:
        state_dict = torch.load(pretrain_path, map_location="cpu")
        # Fix mismatch for older checkpoints
        for name, weights in state_dict.items():
            if 'pointwise' in name:
                state_dict[name] = weights.unsqueeze(-1).unsqueeze(-1)
        # Log missing keys
        ckpt_keys = set(state_dict.keys())
        own_keys = set(model.state_dict().keys())
        missing_keys = own_keys - ckpt_keys
        for k in missing_keys:
            print_with_rank(f"⚠️ Caution: missing key in checkpoint: {k}")
        pretrain(model, state_dict)
    return model


class TransferModel(nn.Module):
    """
    Wrapper to support multiple backbone choices.
    """
    def __init__(self, modelchoice, num_out_classes=2, pretrain_path=None, dropout=None):
        super(TransferModel, self).__init__()
        self.modelchoice = modelchoice

        if modelchoice == 'xception':
            self.model = return_pytorch04_xception(pretrain_path=pretrain_path)
            # adjust final classification head
            if hasattr(self.model, "fc"):
                num_ftrs = self.model.fc.in_features
                if not dropout:
                    self.model.fc = nn.Linear(num_ftrs, num_out_classes)
                else:
                    print('Using dropout', dropout)
                    self.model.fc = nn.Sequential(
                        nn.Dropout(p=dropout),
                        nn.Linear(num_ftrs, num_out_classes)
                    )
            elif hasattr(self.model, "last_linear"):  # in case it's named differently
                num_ftrs = self.model.last_linear.in_features
                self.model.last_linear = nn.Linear(num_ftrs, num_out_classes)
            else:
                raise AttributeError("Xception model missing final classifier layer")

        elif modelchoice == 'resnet34':
            from models_collection.resnet.resnet import resnet34_pretrained
            self.model = resnet34_pretrained(num_classes=num_out_classes)

        elif modelchoice in ["efficientnet-b0", "efficientnet-b1", "efficientnet-b3"]:
            from models_collection.efficientnet.efficientnet import build_efficientnet
            self.model = build_efficientnet(
                modelchoice, num_classes=num_out_classes, pretrain_path=pretrain_path
            )

        else:
            raise ValueError(f"Invalid model choice: {modelchoice}")

    def forward(self, x):
        return self.model(x)


def model_selection(modelname, num_out_classes=2, pretrain_path=None):
    """
    Main selector for models.
    """
    if pretrain_path is None:
        pretrain_path = CHECKPOINTS.get(modelname)

    return TransferModel(
        modelchoice=modelname,
        num_out_classes=num_out_classes,
        pretrain_path=pretrain_path
    )
