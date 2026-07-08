# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

import torch
import torch.nn.functional as F
from .softmax_loss import CrossEntropyLabelSmooth, LabelSmoothingCrossEntropy
from .triplet_loss import TripletLoss
from .center_loss import CenterLoss


def make_loss(cfg, num_classes):    # modified by gu
    sampler = cfg.DATALOADER.SAMPLER
    feat_dim = 2048
    center_criterion = CenterLoss(num_classes=num_classes, feat_dim=feat_dim, use_gpu=True)  # center loss
    if 'triplet' in cfg.MODEL.METRIC_LOSS_TYPE:
        if cfg.MODEL.NO_MARGIN:
            triplet = TripletLoss()
            print("using soft triplet loss for training")
        else:
            triplet = TripletLoss(cfg.SOLVER.MARGIN)  # triplet loss
            print("using triplet loss with margin:{}".format(cfg.SOLVER.MARGIN))
    else:
        print('expected METRIC_LOSS_TYPE should be triplet'
              'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    if cfg.MODEL.IF_LABELSMOOTH == 'on':
        xent = CrossEntropyLabelSmooth(num_classes=num_classes)
        print("label smooth on, numclasses:", num_classes)
    else:
        xent = None

    def _id_loss(score, target):
        if cfg.MODEL.IF_LABELSMOOTH == 'on':
            return xent(score, target)
        return F.cross_entropy(score, target)

    def _sum_global_id(scores, target):
        if isinstance(scores, list):
            return sum(_id_loss(score, target) for score in scores)
        return _id_loss(scores, target)

    def _sum_global_triplet(feats, target):
        if isinstance(feats, list):
            return sum(triplet(feat, target)[0] for feat in feats)
        return triplet(feats, target)[0]

    def _part_diversity_loss(part_attention):
        # part_attention: [B, K, N]
        attn = part_attention / (part_attention.sum(dim=-1, keepdim=True) + 1e-12)
        gram = torch.bmm(attn, attn.transpose(1, 2))  # [B, K, K]
        batch_size, num_parts, _ = gram.shape
        eye = torch.eye(num_parts, device=gram.device, dtype=gram.dtype).unsqueeze(0)
        off_diag = gram * (1.0 - eye)
        return off_diag.pow(2).sum() / (batch_size * num_parts * max(num_parts - 1, 1))

    def _loss_from_outputs(outputs, target, target_cam=None, i2tscore=None):
        global_scores = outputs["global_scores"]
        global_features = outputs["global_features"]
        global_id = _sum_global_id(global_scores, target)
        global_triplet = _sum_global_triplet(global_features, target)
        loss = cfg.MODEL.ID_LOSS_WEIGHT * global_id + cfg.MODEL.TRIPLET_LOSS_WEIGHT * global_triplet

        if i2tscore is not None:
            i2t_loss = _id_loss(i2tscore, target)
            loss = cfg.MODEL.I2T_LOSS_WEIGHT * i2t_loss + loss
        else:
            i2t_loss = global_id.new_tensor(0.0)

        part_id = global_id.new_tensor(0.0)
        part_triplet = global_id.new_tensor(0.0)
        part_diversity = global_id.new_tensor(0.0)
        if cfg.MODEL.PART_ENABLED and "part_scores" in outputs and len(outputs["part_scores"]) > 0:
            part_scores = outputs["part_scores"]
            part_features = outputs["part_features"]
            part_id = sum(_id_loss(score, target) for score in part_scores) / len(part_scores)
            part_triplet = sum(triplet(feat, target)[0] for feat in part_features) / len(part_features)
            part_diversity = _part_diversity_loss(outputs["part_attention"])
            loss = (loss
                    + cfg.MODEL.PART_ID_LOSS_WEIGHT * part_id
                    + cfg.MODEL.PART_TRIPLET_LOSS_WEIGHT * part_triplet
                    + cfg.MODEL.PART_DIVERSITY_LOSS_WEIGHT * part_diversity)

        loss_dict = {
            "global_id": global_id.detach(),
            "global_triplet": global_triplet.detach(),
            "i2t": i2t_loss.detach(),
            "part_id": part_id.detach(),
            "part_triplet": part_triplet.detach(),
            "part_diversity": part_diversity.detach(),
            "total": loss.detach(),
        }
        return loss, loss_dict

    if sampler == 'softmax':
        def loss_func(score=None, feat=None, target=None, *args, **kwargs):
            outputs = kwargs.get("outputs", None)
            if outputs is not None:
                return _loss_from_outputs(outputs, target, kwargs.get("target_cam", None), kwargs.get("i2tscore", None))
            return F.cross_entropy(score, target)

    elif cfg.DATALOADER.SAMPLER == 'softmax_triplet':
        def loss_func(score=None, feat=None, target=None, target_cam=None, i2tscore=None,
                      outputs=None):
            if outputs is not None:
                return _loss_from_outputs(outputs, target, target_cam, i2tscore)
            if cfg.MODEL.METRIC_LOSS_TYPE == 'triplet':
                ID_LOSS = _sum_global_id(score, target)
                TRI_LOSS = _sum_global_triplet(feat, target)
                loss = cfg.MODEL.ID_LOSS_WEIGHT * ID_LOSS + cfg.MODEL.TRIPLET_LOSS_WEIGHT * TRI_LOSS
                if i2tscore is not None:
                    I2TLOSS = _id_loss(i2tscore, target)
                    loss = cfg.MODEL.I2T_LOSS_WEIGHT * I2TLOSS + loss
                return loss
            else:
                print('expected METRIC_LOSS_TYPE should be triplet'
                      'but got {}'.format(cfg.MODEL.METRIC_LOSS_TYPE))

    else:
        print('expected sampler should be softmax, triplet, softmax_triplet or softmax_triplet_center'
              'but got {}'.format(cfg.DATALOADER.SAMPLER))
    return loss_func, center_criterion
