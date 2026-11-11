import torch
import torch.nn as nn
import torch.nn.functional as F
from models_mamba_encoder.gcn_networks import PRGCN
from models_mamba_encoder.position_encoding import PositionalEncodingPermute2D, PositionalEncodingLearned, PositionEmbeddingLearned, TemporalEncoding
from models_mamba_encoder.layers import ConvNet3D, MLP, Encoder3D_noMerge_v2, TransformerEncoderLayer, TransformerEncoder, TransformerDecoderLayer_9Pose, TransformerDecoder_9Pose
from models_mamba_encoder.chirp_networks import MNet

from itertools import repeat
import collections.abc
from misc.misc import (NestedTensor, nested_tensor_from_tensor_list)

from timm.models import create_model
from timm.models.layers import trunc_normal_
# must import models_mamba to use custom models
from models_mamba_encoder import models_mamba_ours

from cplxmodule.nn import CplxLinear
from cplxmodule.nn import CplxModReLU, CplxParameter, CplxModulus, CplxToCplx
from cplxmodule.nn.modules.casting import TensorToCplx
import numpy as np

class Fourier_Net(nn.Module):
    def __init__(self, in_dim, out_dim, shift = False):
        super(Fourier_Net, self).__init__()
        self.doppler_nn = CplxLinear(in_dim, out_dim, bias = False)
        doppler_weights = np.zeros((out_dim, in_dim), dtype=np.complex64)
        for j in range(0, in_dim):
            for h in range(0, out_dim):
                if shift:
                    hh = h + out_dim//2
                    if hh >= out_dim:
                        hh = hh - out_dim
                else:
                    hh = h
                doppler_weights[h][j] = np.exp(-1j * 2 * np.pi * (j * hh / out_dim))
                # doppler_weights[h][j] = np.exp(-1j * 2 * np.pi * (j * hh / in_dim))
        doppler_weights = TensorToCplx()(torch.view_as_real(torch.from_numpy(doppler_weights)))
        self.doppler_nn.weight = CplxParameter(doppler_weights)

    def forward(self, x):
        x = self.doppler_nn(x)
        return x

class HuPRNet_rawradar_3DFFT(nn.Module):
    def __init__(self, cfg):
        super(HuPRNet_rawradar_3DFFT, self).__init__()
        self.numFrames = cfg.DATASET.numFrames
        self.numFilters = cfg.MODEL.numFilters
        self.numGroupFrames = cfg.DATASET.numGroupFrames

        self.ffn = MLP(self.numFilters*8, 1024, 2, 3, dropout=0.1)

        self.range_fourier_hori = Fourier_Net(256, 256, shift = False)
        self.doppler_fourier_hori = Fourier_Net(8, 8, shift = True)
        self.angle_fourier_hori = Fourier_Net(12, 64, shift = True)

        self.range_fourier_vert = Fourier_Net(256, 256, shift = False)
        self.doppler_fourier_vert = Fourier_Net(8, 8, shift = True)
        self.angle_fourier_vert = Fourier_Net(12, 64, shift = True)

        self.chrip3DCNN_hori = MNet(2, self.numFilters, self.numFrames)
        self.chrip3DCNN_vert = MNet(2, self.numFilters, self.numFrames)
        
        self.frame3DCNN_hori = Encoder3D_noMerge_v2(cfg)
        self.frame3DCNN_vert = Encoder3D_noMerge_v2(cfg)

        self.radarEncoder1 = create_model(
            'vim_spatial_temporal_encoder',
            pretrained=False,
            num_classes=0,
            drop_rate=0.0,
            drop_path_rate=0.0,
            drop_block_rate=0,
            img_size=0,
            embed_dim=8*self.numFilters,
            num_patches=16*64*self.numGroupFrames*2,
        )
        print('--- radarEncoder1 ---')
        print('num_classes', self.radarEncoder1.num_classes)
        print('drop_rate', self.radarEncoder1.drop_rate)
        print('drop_path_rate', self.radarEncoder1.drop_path_rate)
        print('drop_block_rate', self.radarEncoder1.drop_block_rate)
        print('img_size', self.radarEncoder1.img_size)
        print('embed_dim', self.radarEncoder1.embed_dim)
        print('num_patches', self.radarEncoder1.num_patches)
        # =============
        self.spatial_embed = nn.Parameter(torch.zeros(1, 16*64*2, 8*self.numFilters))
        self.temporal_embed = nn.Parameter(torch.zeros(self.numGroupFrames, 1, 8*self.numFilters))
        trunc_normal_(self.spatial_embed, std=.02)
        trunc_normal_(self.temporal_embed, std=.02)
        # =============

        decoder_layer1 = TransformerDecoderLayer_9Pose(cfg, d_model=8*self.numFilters, 
                                                 nhead=8, dim_feedforward=1024, activation='relu')
        self.radarDecoder1 = TransformerDecoder_9Pose(decoder_layer1, 6)

        self.query_spatial_embed = nn.Parameter(torch.zeros(14, 8*self.numFilters))
        self.query_temporal_embed = nn.Parameter(torch.zeros(self.numGroupFrames, 8*self.numFilters))
        trunc_normal_(self.query_spatial_embed, std=.02)
        trunc_normal_(self.query_temporal_embed, std=.02)

        # 012
        # self.idxTxRxHori = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]
        # 102
        # self.idxTxRxHori = [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7]
        # 021
        self.idxTxRxHori = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

        # 012
        self.idxTxRxVert = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]
        # 102
        # self.idxTxRxVert = [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7]
        # 021
        # self.idxTxRxVert = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

        self.cfg = cfg

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "dist_token", "cls_token_head", "cls_token_tail", "query_embed1", "query_embed2"}

    def forward(self, hori_real, hori_imag, vert_real, vert_imag):
        b, _, _, _, _ = hori_real.shape

        hori_data = torch.complex(hori_real, hori_imag)                                              # [b, numGroupFrames, 8, 12, 256]
        hori_data = hori_data[:, :, :, self.idxTxRxHori, :]                                              # [b, numGroupFrames, 8, 12, 256]
        hori_data = self.range_fourier_hori(hori_data)                                               # [b, numGroupFrames, 8, 12, 256]
        hori_data = self.doppler_fourier_hori(hori_data.permute(0, 1, 3, 4, 2))                      # [b, numGroupFrames, 12, 256, 8]
        hori_data = self.angle_fourier_hori(hori_data.permute(0, 1, 4, 3, 2)).permute(0, 1, 2, 4, 3) # [b, numGroupFrames, 8, 64, 256]

        vert_data = torch.complex(vert_real, vert_imag)                                              # [b, numGroupFrames, 8, 12, 256]
        vert_data = vert_data[:, :, :, self.idxTxRxVert, :]
        vert_data = self.range_fourier_vert(vert_data)                                               # [b, numGroupFrames, 8, 12, 256]
        vert_data = self.doppler_fourier_vert(vert_data.permute(0, 1, 3, 4, 2))                      # [b, numGroupFrames, 12, 256, 8]
        vert_data = self.angle_fourier_vert(vert_data.permute(0, 1, 4, 3, 2)).permute(0, 1, 2, 4, 3) # [b, numGroupFrames, 8, 64, 256]

        hori_data = torch.stack((hori_data.real, hori_data.imag), dim=2) # [b, numGroupFrames, 2, 8, 64, 256]
        hori_data = self.chrip3DCNN_hori(hori_data.view(b*self.numGroupFrames, 2, 8, 64, 256).contiguous()) # [b*numGroupFrames, numFilters, 64, 256]
        hori_feats1 = self.frame3DCNN_hori(hori_data.view(b, self.numGroupFrames, self.numFilters, 64, 256).permute(0, 2, 1, 3, 4).contiguous()) # [b, numFilters*8, numGroupFrames, 16, 64]

        vert_data = torch.stack((vert_data.real, vert_data.imag), dim=2) # [b, numGroupFrames, 2, 8, 64, 256]
        vert_data = self.chrip3DCNN_vert(vert_data.view(b*self.numGroupFrames, 2, 8, 64, 256).contiguous()) # [b*numGroupFrames, numFilters, 64, 256]
        vert_feats1 = self.frame3DCNN_vert(vert_data.view(b, self.numGroupFrames, self.numFilters, 64, 256).permute(0, 2, 1, 3, 4).contiguous()) # [b, numFilters*8, numGroupFrames, 16, 64]

        hori_feats1 = hori_feats1.view(b, self.numFilters*8, self.numGroupFrames, 16*64) # [b, numFilters*8, numGroupFrames, 16*64]
        vert_feats1 = vert_feats1.view(b, self.numFilters*8, self.numGroupFrames, 16*64) # [b, numFilters*8, numGroupFrames, 16*64]
        feats1 = torch.cat((hori_feats1, vert_feats1), 3).view(b,self.numFilters*8,-1).permute(0,2,1).contiguous() # [b, numFilters*8, numGroupFrames, 2*16*64] -> [b, numGroupFrames*2*16*64, numFilters*8]
        # query_embed1 = (self.query_spatial_embed + self.query_temporal_embed).unsqueeze(0).repeat(b, 1, 1, 1) # [b, numGroupFrames, 14, numFilters*8]
        # tgt = torch.zeros_like(query_embed1)
        tgt = torch.zeros(b, self.numGroupFrames, 14, 8*self.numFilters).to(feats1.device) # [b, numGroupFrames, 14, numFilters*8]

        poses1 = (self.spatial_embed+self.temporal_embed).view(-1, 8*self.numFilters)
        feats1 = feats1 + poses1

        memory1 = self.radarEncoder1(feats1, return_features=True)
        output = self.radarDecoder1(tgt,
                                    memory1,
                                    pos=poses1,
                                    query_pos_Spl=self.query_spatial_embed,
                                    query_pos_Tmp=self.query_temporal_embed,)

        keypos = self.ffn(output)
        return {'keypos': keypos}