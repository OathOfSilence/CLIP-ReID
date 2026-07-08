import torch
import torch.nn as nn
import numpy as np
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
_tokenizer = _Tokenizer()
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from .part_decoder import PartAwareDecoder

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts): 
        x = prompts + self.positional_embedding.type(self.dtype) 
        x = x.permute(1, 0, 2)  # NLD -> LND 
        x = self.transformer(x) 
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype) 

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection 
        return x

class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, cfg):
        super(build_transformer, self).__init__()
        self.model_name = cfg.MODEL.NAME
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.use_part_feature = cfg.TEST.USE_PART_FEATURE
        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.camera_num = camera_num
        self.view_num = view_num
        self.sie_coe = cfg.MODEL.SIE_COE   

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.classifier_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        self.h_resolution = int((cfg.INPUT.SIZE_TRAIN[0]-16)//cfg.MODEL.STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT.SIZE_TRAIN[1]-16)//cfg.MODEL.STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL.STRIDE_SIZE[0]
        clip_model = load_clip_to_cpu(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size)
        # ===== 添加CPU支持=====
        # 检查 CUDA 是否可用，否则使用 CPU
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # 将模型移动到指定设备
        clip_model.to(device)

        self.image_encoder = clip_model.visual

        if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num * view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_CAMERA:
            self.cv_embed = nn.Parameter(torch.zeros(camera_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(camera_num))
        elif cfg.MODEL.SIE_VIEW:
            self.cv_embed = nn.Parameter(torch.zeros(view_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)
            print('camera number is : {}'.format(view_num))

        dataset_name = cfg.DATASETS.NAMES
        self.prompt_learner = PromptLearner(num_classes, dataset_name, clip_model.dtype, clip_model.token_embedding)
        self.part_enabled = self.model_name == 'ViT-B-16' and cfg.MODEL.PART_ENABLED
        if self.part_enabled:
            self.num_parts = cfg.MODEL.PART_NUM
            self.part_dim = cfg.MODEL.PART_DIM
            self.part_decoder = PartAwareDecoder(
                input_dim=self.in_planes,
                part_dim=cfg.MODEL.PART_DIM,
                num_parts=cfg.MODEL.PART_NUM,
                num_heads=cfg.MODEL.PART_HEADS,
                ffn_dim=cfg.MODEL.PART_FFN_DIM,
                dropout=cfg.MODEL.PART_DROPOUT,
                num_layers=cfg.MODEL.PART_DECODER_LAYERS,
            )
            self.part_bottlenecks = nn.ModuleList([
                nn.BatchNorm1d(cfg.MODEL.PART_DIM)
                for _ in range(cfg.MODEL.PART_NUM)
            ])
            self.part_classifiers = nn.ModuleList([
                nn.Linear(cfg.MODEL.PART_DIM, self.num_classes, bias=False)
                for _ in range(cfg.MODEL.PART_NUM)
            ])
            for bn in self.part_bottlenecks:
                bn.bias.requires_grad_(False)
                bn.apply(weights_init_kaiming)
            for classifier in self.part_classifiers:
                classifier.apply(weights_init_classifier)
        else:
            self.num_parts = 0
            self.part_dim = 0

        self.text_encoder = TextEncoder(clip_model)

    def forward(self, x = None, label=None, get_image = False, get_text = False, cam_label= None, view_label=None):
        if get_text == True:
            prompts = self.prompt_learner(label) 
            text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
            return text_features

        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x) 
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16':
                return image_features_proj[:,0]
        
        if self.model_name == 'RN50':
            image_features_last, image_features, image_features_proj = self.image_encoder(x) 
            img_feature_last = nn.functional.avg_pool2d(image_features_last, image_features_last.shape[2:4]).view(x.shape[0], -1) 
            img_feature = nn.functional.avg_pool2d(image_features, image_features.shape[2:4]).view(x.shape[0], -1) 
            img_feature_proj = image_features_proj[0]

        elif self.model_name == 'ViT-B-16':
            if cam_label != None and view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
            elif cam_label != None:
                cv_embed = self.sie_coe * self.cv_embed[cam_label]
            elif view_label!=None:
                cv_embed = self.sie_coe * self.cv_embed[view_label]
            else:
                cv_embed = None
            image_features_last, image_features, image_features_proj = self.image_encoder(x, cv_embed) 
            img_feature_last = image_features_last[:,0]
            img_feature = image_features[:,0]
            img_feature_proj = image_features_proj[:,0]

        part_features = None
        part_attn = None
        part_bn_features = []
        part_scores = []
        if self.part_enabled:
            patch_tokens = image_features[:, 1:, :]  # [B, N, 768]
            assert patch_tokens.ndim == 3
            assert patch_tokens.shape[-1] == self.in_planes
            part_features, part_attn = self.part_decoder(patch_tokens)  # [B, K, D], [B, K, N]
            for k in range(self.num_parts):
                raw_part = part_features[:, k, :]
                bn_part = self.part_bottlenecks[k](raw_part)
                part_bn_features.append(bn_part)
                if self.training:
                    part_scores.append(self.part_classifiers[k](bn_part))

        feat = self.bottleneck(img_feature) 
        feat_proj = self.bottleneck_proj(img_feature_proj) 
        
        if self.training:
            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)
            if self.part_enabled:
                return {
                    "global_scores": [cls_score, cls_score_proj],
                    "global_features": [img_feature_last, img_feature, img_feature_proj],
                    "image_text_feature": img_feature_proj,
                    "part_scores": part_scores,
                    "part_features": [part_features[:, k, :] for k in range(self.num_parts)],
                    "part_bn_features": part_bn_features,
                    "part_attention": part_attn,
                }
            return [cls_score, cls_score_proj], [img_feature_last, img_feature, img_feature_proj], img_feature_proj

        else:
            if self.neck_feat == 'after':
                # print("Test with feature after BN")
                global_test_feature = torch.cat([feat, feat_proj], dim=1)
                if self.part_enabled and self.use_part_feature:
                    part_test_feature = torch.cat(part_bn_features, dim=1)
                    return torch.cat([global_test_feature, part_test_feature], dim=1)
                return global_test_feature
            else:
                global_test_feature = torch.cat([img_feature, img_feature_proj], dim=1)
                if self.part_enabled and self.use_part_feature:
                    part_test_feature = torch.cat(
                        [part_features[:, k, :] for k in range(self.num_parts)], dim=1
                    )
                    return torch.cat([global_test_feature, part_test_feature], dim=1)
                return global_test_feature


    def _load_compatible_state_dict(self, param_dict, source_path):
        own_state = self.state_dict()
        loaded, unexpected, mismatched = [], [], []
        cleaned = {}
        for key, value in param_dict.items():
            name = key.replace('module.', '')
            if name not in own_state:
                unexpected.append(name)
                continue
            if own_state[name].shape != value.shape:
                mismatched.append((name, tuple(value.shape), tuple(own_state[name].shape)))
                continue
            cleaned[name] = value
            loaded.append(name)
        missing, _ = self.load_state_dict(cleaned, strict=False)
        missing_part = [key for key in missing if key.startswith('part_')]
        print('Loading pretrained model from {}'.format(source_path))
        print('Loaded parameters: {}'.format(len(loaded)))
        print('Missing part parameters: {}'.format(missing_part))
        print('Unexpected parameters: {}'.format(unexpected))
        print('Shape-mismatched parameters: {}'.format(mismatched))

    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        self._load_compatible_state_dict(param_dict, trained_path)

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        self._load_compatible_state_dict(param_dict, model_path)


def make_model(cfg, num_class, camera_num, view_num):
    model = build_transformer(num_class, camera_num, view_num, cfg)
    return model


from .clip import clip
def load_clip_to_cpu(backbone_name, h_resolution, w_resolution, vision_stride_size):
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict(), h_resolution, w_resolution, vision_stride_size)

    return model

class PromptLearner(nn.Module):
    def __init__(self, num_class, dataset_name, dtype, token_embedding):
        super().__init__()
        if dataset_name == "VehicleID" or dataset_name == "veri":
            ctx_init = "A photo of a X X X X vehicle."
        else:
            ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4
        
        # ===== 添加cpu支持 =====
        # 确保这里的 device 变量和之前定义模型时的一致
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # 修改这一行
        tokenized_prompts = clip.tokenize(ctx_init).to(device)
        
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype) 
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype) 
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors) 

        
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])  
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx: , :])  
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label):
        cls_ctx = self.cls_ctx[label] 
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1) 
        suffix = self.token_suffix.expand(b, -1, -1) 
            
        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                cls_ctx,     # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        ) 

        return prompts 

