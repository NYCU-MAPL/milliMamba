import math
import torch
# import torch.nn as nn
import torch.nn.functional as F
from models_mamba_encoder.gcn_networks import PRGCN

import copy
from torch import nn, Tensor
from typing import Optional, List

from collections import OrderedDict
from timm.models.layers import DropPath

class BasicBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, batchnorm=True, activation=nn.ReLU):
        super(BasicBlock2D, self).__init__()
        if batchnorm:
            self.main = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                nn.BatchNorm2d(out_channels),
                activation(),
                nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.main = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                activation(),
                nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, bias=False),
            )
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            )
        self.relu = activation()
    
    def forward(self, x):
        residual = self.downsample(x)
        out = self.main(x) + residual
        out = self.relu(out)
        return out

class BasicBlock2D_Mick_v2(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, batchnorm=True, activation=nn.ReLU):
        super(BasicBlock2D_Mick_v2, self).__init__()
        if batchnorm:
            self.main = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                nn.BatchNorm2d(out_channels),
                activation(),
                nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            else:
                self.downsample = nn.Identity()
        else:
            self.main = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                activation(),
                nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
            )
            if in_channels != out_channels:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
                )
            else:
                self.downsample = nn.Identity()
        self.relu = activation()
    
    def forward(self, x):
        residual = self.downsample(x)
        out = self.main(x) + residual
        out = self.relu(out)
        return out
    
class Encoder2D(nn.Module):
    def __init__(self, cfg):
        super(Encoder2D, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.layer1 = nn.Sequential(
            nn.Conv2d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock2D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=(0.5, 0.5), mode='bilinear', align_corners=True),
            BasicBlock2D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock2D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=(0.5, 0.5), mode='bilinear', align_corners=True),
            BasicBlock2D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock2D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps

class ConvNet3D(nn.Module):
    def __init__(self, dropout=0):
        super(ConvNet3D, self).__init__()
        self.layer1 =   nn.Sequential(
                            nn.Conv3d(1, 8, kernel_size = 3, stride = 1, padding = 1, bias = False),
                            nn.Dropout(dropout),
                            new3DBlock(8, 8, 3, 1, 1, do=dropout))

        self.layer2 =   nn.Sequential(
                            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
                            new3DBlock(8, 16, 3, 1, 1, do=dropout),
                            new3DBlock(16, 16, 3, 1, 1, do=dropout))

        self.layer3 =   nn.Sequential(
                            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
                            new3DBlock(16, 32, 3, 1, 1, do=dropout),
                            new3DBlock(32, 32, 3, 1, 1, do=dropout))
        
        self.layer4 =   nn.Sequential(
                            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
                            new3DBlock(32, 64, 3, 1, 1, do=dropout),
                            new3DBlock(64, 64, 3, 1, 1, do=dropout))
        
        self.tempMerge1 = nn.Conv3d(16, 16, (4,1,1), 1, 0, bias=False)
        self.tempMerge2 = nn.Conv3d(32, 32, (2,1,1), 1, 0, bias=False) # 5,9,11
        # self.tempMerge2 = nn.Conv3d(32, 32, (3,1,1), 1, 0, bias=False) # 7,13

    def forward(self, x):
        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        out2 = self.tempMerge1(out2)
        out3 = self.tempMerge2(out3)
        return out2.squeeze(2), out3.squeeze(2), out4.squeeze(2)

# for 2 scales tramsformer because of the VRAM issue (number of tokens)
class ConvNet3D_v2(nn.Module):
    def __init__(self, dropout=0):
        super(ConvNet3D_v2, self).__init__()
        self.layer1 =   nn.Sequential(
                            # nn.Conv3d(1, 8, kernel_size = 3, stride = 1, padding = 1, bias = False),
                            nn.Conv3d(8, 8, kernel_size = 3, stride = 1, padding = 1, bias = False),
                            nn.Dropout(dropout),
                            new3DBlock(8, 8, 3, 1, 1, do=dropout))

        self.layer2 =   nn.Sequential(
                            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
                            new3DBlock(8, 16, 3, 1, 1, do=dropout),
                            new3DBlock(16, 16, 3, 1, 1, do=dropout))

        self.layer3 =   nn.Sequential(
                            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
                            new3DBlock(16, 32, 3, 1, 1, do=dropout),
                            new3DBlock(32, 32, 3, 1, 1, do=dropout))
        
        self.layer4 =   nn.Sequential(
                            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
                            new3DBlock(32, 64, 3, 1, 1, do=dropout),
                            new3DBlock(64, 64, 3, 1, 1, do=dropout))
        
        self.tempMerge1 = nn.Conv3d(16, 16, (4,1,1), 1, 0, bias=False)
        self.tempMerge2 = nn.Conv3d(32, 32, (2,1,1), 1, 0, bias=False) # 5,9,11
        # self.tempMerge2 = nn.Conv3d(32, 32, (3,1,1), 1, 0, bias=False) # 7,13

    def forward(self, x):
        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        out4 = self.layer4(out3)
        out2 = self.tempMerge1(out2)
        out3 = self.tempMerge2(out3)
        return out2.squeeze(2), out3.squeeze(2), out4.squeeze(2)

class ConvNet3D_3layers_noMerge(nn.Module):
    def __init__(self, dropout=0):
        super(ConvNet3D_3layers_noMerge, self).__init__()
        self.layer1 =   nn.Sequential(
                            nn.Conv3d(1, 16, kernel_size = 3, stride = 1, padding = 1, bias = False),
                            nn.Dropout(dropout),
                            new3DBlock(16, 16, 3, 1, 1, do=dropout))

        self.layer2 =   nn.Sequential(
                            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
                            new3DBlock(16, 32, 3, 1, 1, do=dropout),
                            new3DBlock(32, 32, 3, 1, 1, do=dropout))

        self.layer3 =   nn.Sequential(
                            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
                            new3DBlock(32, 64, 3, 1, 1, do=dropout),
                            new3DBlock(64, 64, 3, 1, 1, do=dropout))

    def forward(self, x):
        out1 = self.layer1(x)
        out2 = self.layer2(out1)
        out3 = self.layer3(out2)
        return out3

class new3DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, activation=nn.ReLU, do=0):
        super(new3DBlock, self).__init__()
        self.main = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm3d(out_channels),
            activation(),
            nn.Dropout(do),
            nn.Conv3d(out_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.Dropout(do)
        )
        self.downsample = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.Dropout(do)
        )
        self.relu = activation()
    
    def forward(self, x):
        residual = self.downsample(x)
        out = self.main(x) + residual
        out = self.relu(out)
        return out

class BasicBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, batchnorm=True, activation=nn.ReLU):
        super(BasicBlock3D, self).__init__()
        if batchnorm:
            self.main = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                nn.BatchNorm3d(out_channels),
                activation(),
                nn.Conv3d(out_channels, out_channels, kernel_size, stride, padding, bias=False),
                nn.BatchNorm3d(out_channels),
            )
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 3, 1, 1, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.main = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                activation(),
                nn.Conv3d(out_channels, out_channels, kernel_size, stride, padding, bias=False),
            )
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 3, 1, 1, bias=False),
            )
        self.relu = activation()
    
    def forward(self, x):
        residual = self.downsample(x)
        out = self.main(x) + residual
        out = self.relu(out)
        return out

class BasicBlock3D_Mick(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, batchnorm=True, activation=nn.ReLU):
        super(BasicBlock3D_Mick, self).__init__()
        if batchnorm:
            self.main = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                nn.BatchNorm3d(out_channels),
                activation(),
                nn.Conv3d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
                nn.BatchNorm3d(out_channels),
            )
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 3, stride, 1, bias=False),
                nn.BatchNorm3d(out_channels),
            )
        else:
            self.main = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                activation(),
                nn.Conv3d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
            )
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 3, stride, 1, bias=False),
            )
        self.relu = activation()
    
    def forward(self, x):
        residual = self.downsample(x)
        out = self.main(x) + residual
        out = self.relu(out)
        return out
    
class BasicBlock3D_Mick_v2(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, batchnorm=True, activation=nn.ReLU):
        super(BasicBlock3D_Mick_v2, self).__init__()
        if batchnorm:
            self.main = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                nn.BatchNorm3d(out_channels),
                activation(),
                nn.Conv3d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
                nn.BatchNorm3d(out_channels),
            )
            if in_channels != out_channels:
                self.downsample = nn.Sequential(
                    nn.Conv3d(in_channels, out_channels, 3, stride, 1, bias=False),
                    nn.BatchNorm3d(out_channels),
                )
            else:
                self.downsample = nn.Identity()
        else:
            self.main = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
                activation(),
                nn.Conv3d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
            )
            if in_channels != out_channels:
                self.downsample = nn.Sequential(
                    nn.Conv3d(in_channels, out_channels, 3, stride, 1, bias=False),
                )
            else:
                self.downsample = nn.Identity()
        self.relu = activation()
    
    def forward(self, x):
        residual = self.downsample(x)
        out = self.main(x) + residual
        out = self.relu(out)
        return out

class MultiScaleCrossSelfAttentionPRGCN(nn.Module):
    def __init__(self, cfg, batchnorm=True, activation=nn.ReLU):
        super(MultiScaleCrossSelfAttentionPRGCN, self).__init__()
        self.numGroupFrames = cfg.DATASET.numGroupFrames
        self.numFilters = cfg.MODEL.numFilters
        self.width = cfg.DATASET.heatmapSize
        self.height = cfg.DATASET.heatmapSize
        self.numKeypoints = cfg.DATASET.numKeypoints

        '''self.decoderLayer3 = nn.Sequential(
            BasicBlock2D(self.numFilters*8*4, self.numFilters*8, 3, 1, 1, batchnorm, activation),
            BasicBlock2D(self.numFilters*8, self.numFilters*4, 3, 1, 1, batchnorm, activation),
            nn.Upsample(scale_factor=2.0, mode='bilinear', align_corners=True),
        )
        self.decoderLayer2 = nn.Sequential(
            BasicBlock2D(self.numFilters*4*5, self.numFilters*4, 3, 1, 1, batchnorm, activation),
            BasicBlock2D(self.numFilters*4, self.numFilters*2, 3, 1 ,1, batchnorm, activation),
            nn.Upsample(scale_factor=2.0, mode='bilinear', align_corners=True),
        )
        self.decoderLayer1 = nn.Sequential(
            BasicBlock2D(self.numFilters*2*5, self.numFilters*2, 3, 1, 1, batchnorm, activation),
            BasicBlock2D(self.numFilters*2, self.numFilters, 3, 1, 1, batchnorm, activation),
            nn.Conv2d(self.numFilters, self.numKeypoints, 1, 1, 0, bias=False),
        )'''
        self.decoderLayer3 = nn.Sequential(
            BasicBlock2D(self.numFilters*8*4, self.numFilters*8, 3, 1, 1, batchnorm, activation),
        )
        self.decoderLayer2 = nn.Sequential(
            BasicBlock2D(self.numFilters*4*4, self.numFilters*4, 3, 1, 1, batchnorm, activation),
        )
        self.decoderLayer1 = nn.Sequential(
            BasicBlock2D(self.numFilters*2*4, self.numFilters*2, 3, 1, 1, batchnorm, activation),
        )

        A = torch.tensor([
            [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],#RHip
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],#RKnee
            [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],#RAnkle
            [1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],#LHip
            [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],#LKnee
            [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],#LAnkle
            [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],#Neck
            [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],#Head
            [0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0],#LShoulder
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],#LElbow
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],#LWrist
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0],#RShoulder
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],#RElbow
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]#RWrist
        ], dtype=torch.float).cuda()
        self.gcn = PRGCN(cfg, A)

        filterList = [self.numFilters*8, self.numFilters*4, self.numFilters*2]
        self.phi_cross_hori = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.theta_cross_hori = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.phi_cross_vert = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.theta_cross_vert = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.phi_self_hori = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.theta_self_hori = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.phi_self_vert = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.theta_self_vert = nn.ModuleList([nn.Conv2d(i, i, 1, 1, 0, bias=False) for i in filterList])
        self.sigmoid = nn.Sigmoid()
    
    def attention(self, k, q, maps):
        b, c, h, w  = maps.size()
        k, q = k.view(b, c, h * w), q.view(b, c, h * w)
        spat_attn = torch.einsum('bij,bik->bjk', (k, q))
        maps = maps.view(b, c, h * w)
        maps = torch.einsum('bci,bik->bck', (maps, F.softmax(spat_attn, 1)))
        maps = maps.view(b, c, h, w)
        return maps

    def forward(self, ral1maps, ral2maps, ramaps, rel1maps, rel2maps, remaps):
        ramaps_res = ramaps
        remaps_res = remaps
        k3_c_hori = self.phi_cross_hori[0](ramaps)
        q3_c_vert = self.theta_cross_vert[0](remaps)
        k3_c_vert = self.phi_cross_vert[0](remaps)
        q3_c_hori = self.theta_cross_hori[0](ramaps)
        k3_hori = self.phi_self_hori[0](ramaps)
        q3_hori = self.theta_self_hori[0](ramaps)
        k3_vert = self.phi_self_vert[0](remaps)
        q3_vert = self.theta_self_vert[0](remaps)
        ramaps_cross = self.attention(k3_c_hori, q3_c_vert, ramaps) + ramaps_res
        ramaps_self = self.attention(k3_hori, q3_hori, ramaps)
        remaps_cross = self.attention(k3_c_vert, q3_c_hori, remaps) + remaps_res
        remaps_self = self.attention(k3_vert, q3_vert, remaps)
        map3 = torch.cat((ramaps_cross, ramaps_self, remaps_cross, remaps_self), 1)
        # maps = self.decoderLayer3(torch.cat((ramaps_cross, ramaps_self, remaps_cross, remaps_self), 1)) 

        ral2maps_res = ral2maps
        rel2maps_res = rel2maps
        k2_c_hori = self.phi_cross_hori[1](ral2maps)
        q2_c_vert = self.theta_cross_vert[1](rel2maps)
        k2_c_vert = self.phi_cross_vert[1](rel2maps)
        q2_c_hori = self.theta_cross_hori[1](ral2maps)
        k2_hori = self.phi_self_hori[1](ral2maps)
        q2_hori = self.theta_self_hori[1](ral2maps)
        k2_vert = self.phi_self_vert[1](rel2maps)
        q2_vert = self.theta_self_vert[1](rel2maps)
        ral2maps_cross = self.attention(k2_c_hori, q2_c_vert, ral2maps) + ral2maps_res
        ral2maps_self = self.attention(k2_hori, q2_hori, ral2maps)
        rel2maps_cross = self.attention(k2_c_vert, q2_c_hori, rel2maps) + rel2maps_res
        rel2maps_self = self.attention(k2_vert, q2_vert, rel2maps)
        map2 = torch.cat((ral2maps_cross, ral2maps_self, rel2maps_cross, rel2maps_self), 1)
        # maps = self.decoderLayer2(torch.cat((maps, ral2maps_cross, ral2maps_self, rel2maps_cross, rel2maps_self), 1)) 

        ral1maps_res = ral1maps
        rel1maps_res = rel1maps
        k1_c_hori = self.phi_cross_hori[2](ral1maps)
        q1_c_vert = self.theta_cross_vert[2](rel1maps)
        k1_c_vert = self.phi_cross_vert[2](rel1maps)
        q1_c_hori = self.theta_cross_hori[2](ral1maps)
        k1_hori = self.phi_self_hori[2](ral1maps)
        q1_hori = self.theta_self_hori[2](ral1maps)
        k1_vert = self.phi_self_vert[2](rel1maps)
        q1_vert = self.theta_self_vert[2](rel1maps)
        ral1maps_cross = self.attention(k1_c_hori, q1_c_vert, ral1maps) + ral1maps_res
        ral1maps_self = self.attention(k1_hori, q1_hori, ral1maps)
        rel1maps_cross = self.attention(k1_c_vert, q1_c_hori, rel1maps) + rel1maps_res
        rel1maps_self = self.attention(k1_vert, q1_vert, rel1maps)
        map1 = torch.cat((ral1maps_cross, ral1maps_self, rel1maps_cross, rel1maps_self), 1)
        return map1, map2, map3
        # maps = self.decoderLayer1(torch.cat((maps, ral1maps_cross, ral1maps_self, rel1maps_cross, rel1maps_self), 1)) 
        # gcn_output = self.gcn(maps)
        # return maps, gcn_output

class Encoder3D(nn.Module):
    def __init__(self, cfg, batchnorm=True, activation=nn.ReLU):
        super(Encoder3D, self).__init__()
        #self.numFrames = cfg.DATASET.numFrames
        self.numGroupFrames = cfg.DATASET.numGroupFrames # for 60
        self.numFilters = cfg.MODEL.numFilters
        self.width = cfg.DATASET.heatmapSize
        self.height = cfg.DATASET.heatmapSize
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
        self.l1temporalMerge = nn.Conv3d(self.numFilters*2, self.numFilters*2, (self.numGroupFrames, 1, 1), 1, 0, bias=False)
        self.l2temporalMerge = nn.Conv3d(self.numFilters*4, self.numFilters*4, (self.numGroupFrames//2, 1, 1), 1, 0, bias=False)
        self.temporalMerge = nn.Conv3d(self.numFilters*8, self.numFilters*8, (self.numGroupFrames//4, 1, 1), 1, 0, bias=False)
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        maps = self.temporalMerge(l3maps).squeeze(2)
        return self.l1temporalMerge(l1maps).squeeze(2), self.l2temporalMerge(l2maps).squeeze(2), maps
    
class Encoder3D_ver2(nn.Module):
    def __init__(self, cfg, batchnorm=True, activation=nn.ReLU):
        super(Encoder3D_ver2, self).__init__()
        #self.numFrames = cfg.DATASET.numFrames
        self.numGroupFrames = cfg.DATASET.numGroupFrames # for 60
        self.numFilters = cfg.MODEL.numFilters
        self.width = cfg.DATASET.heatmapSize
        self.height = cfg.DATASET.heatmapSize
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
        # self.l1temporalMerge = nn.Conv3d(self.numFilters*2, self.numFilters*2, (self.numGroupFrames, 1, 1), 1, 0, bias=False)
        self.l2temporalMerge = nn.Conv3d(self.numFilters*4, self.numFilters*4, (self.numGroupFrames//2, 1, 1), 1, 0, bias=False)
        self.temporalMerge = nn.Conv3d(self.numFilters*8, self.numFilters*8, (self.numGroupFrames//4, 1, 1), 1, 0, bias=False)
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        maps = self.temporalMerge(l3maps).squeeze(2)
        return self.l2temporalMerge(l2maps).squeeze(2), maps
    
class Encoder3D_cubelearn(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_cubelearn, self).__init__()
        #self.numFrames = cfg.DATASET.numFrames
        self.numGroupFrames = cfg.DATASET.numGroupFrames # for 60
        self.numFilters = cfg.MODEL.numFilters
        self.width = cfg.DATASET.heatmapSize
        self.height = cfg.DATASET.heatmapSize
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
        # self.l1temporalMerge = nn.Conv3d(self.numFilters*2, self.numFilters*2, (self.numGroupFrames, 1, 1), 1, 0, bias=False)
        # self.l2temporalMerge = nn.Conv3d(self.numFilters*4, self.numFilters*4, (self.numGroupFrames//2, 1, 1), 1, 0, bias=False)
        self.temporalMerge = nn.Conv3d(self.numFilters*8, self.numFilters*8, (self.numGroupFrames//4, 1, 1), 1, 0, bias=False)
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        maps = self.temporalMerge(l3maps).squeeze(2)
        return None, None, maps
    
class Encoder3D_ConvDownScale(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_ConvDownScale, self).__init__()
        #self.numFrames = cfg.DATASET.numFrames
        self.numGroupFrames = cfg.DATASET.numGroupFrames # for 60
        self.numFilters = cfg.MODEL.numFilters
        self.width = cfg.DATASET.heatmapSize
        self.height = cfg.DATASET.heatmapSize
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D_Mick(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            BasicBlock3D_Mick(self.numFilters*2, self.numFilters*4, 3, 2, 1),
            BasicBlock3D_Mick(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            BasicBlock3D_Mick(self.numFilters*4, self.numFilters*8, 3, 2, 1),
            BasicBlock3D_Mick(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
        # self.l1temporalMerge = nn.Conv3d(self.numFilters*2, self.numFilters*2, (self.numGroupFrames, 1, 1), 1, 0, bias=False)
        # self.l2temporalMerge = nn.Conv3d(self.numFilters*4, self.numFilters*4, (self.numGroupFrames//2, 1, 1), 1, 0, bias=False)
        self.temporalMerge = nn.Conv3d(self.numFilters*8, self.numFilters*8, (self.numGroupFrames//3, 1, 1), 1, 0, bias=False)
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        maps = self.temporalMerge(l3maps).squeeze(2)
        return None, None, maps
    
class Encoder3D_Angle64(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_Angle64, self).__init__()
        #self.numFrames = cfg.DATASET.numFrames
        self.numGroupFrames = cfg.DATASET.numGroupFrames # for 60
        self.numFilters = cfg.MODEL.numFilters
        self.width = cfg.DATASET.heatmapSize
        self.height = cfg.DATASET.heatmapSize
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=(0.5, 1, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=(0.5, 1, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
        # self.l1temporalMerge = nn.Conv3d(self.numFilters*2, self.numFilters*2, (self.numGroupFrames, 1, 1), 1, 0, bias=False)
        # self.l2temporalMerge = nn.Conv3d(self.numFilters*4, self.numFilters*4, (self.numGroupFrames//2, 1, 1), 1, 0, bias=False)
        self.temporalMerge = nn.Conv3d(self.numFilters*8, self.numFilters*8, (self.numGroupFrames//4, 1, 1), 1, 0, bias=False)
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        maps = self.temporalMerge(l3maps).squeeze(2)
        return None, None, maps

class Encoder3D_noMerge(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_noMerge, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps
    
class Encoder3D_noMerge_v2(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_noMerge_v2, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps
    
class Encoder3D_noMerge_ChirpAsChannel(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_noMerge_ChirpAsChannel, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.numFrames = cfg.DATASET.numFrames
        self.layer1 = nn.Sequential(
            nn.Conv3d(2*self.numFrames, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps
    
class Encoder3D_noMerge_ChirpMean(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_noMerge_ChirpMean, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.layer1 = nn.Sequential(
            nn.Conv3d(2, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=(0.5, 0.5, 1), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=(0.5, 0.5, 1), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps
    
class Encoder3D_noMerge_MMVR(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_noMerge_MMVR, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.layer1 = nn.Sequential(
            nn.Conv3d(1, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 0.5, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps

class Encoder3D_ConvDownScale_MMVR(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_ConvDownScale_MMVR, self).__init__()
        #self.numFrames = cfg.DATASET.numFrames
        self.numGroupFrames = cfg.DATASET.numGroupFrames # for 60
        self.numFilters = cfg.MODEL.numFilters
        self.width = cfg.DATASET.heatmapSize
        self.height = cfg.DATASET.heatmapSize
        self.layer1 = nn.Sequential(
            nn.Conv3d(1, self.numFilters*2, 3, 1, 1),
            BasicBlock3D_Mick_v2(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            BasicBlock3D_Mick_v2(self.numFilters*2, self.numFilters*4, 3, (2, 2, 1), 1),
            BasicBlock3D_Mick_v2(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            BasicBlock3D_Mick_v2(self.numFilters*4, self.numFilters*8, 3, 2, 1),
            BasicBlock3D_Mick_v2(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
        # self.l1temporalMerge = nn.Conv3d(self.numFilters*2, self.numFilters*2, (self.numGroupFrames, 1, 1), 1, 0, bias=False)
        # self.l2temporalMerge = nn.Conv3d(self.numFilters*4, self.numFilters*4, (self.numGroupFrames//2, 1, 1), 1, 0, bias=False)
        # self.temporalMerge = nn.Conv3d(self.numFilters*8, self.numFilters*8, (self.numGroupFrames//3, 1, 1), 1, 0, bias=False)
        self.temporalMerge = nn.Conv3d(self.numFilters*8, self.numFilters*8, (2, 1, 1), 1, 0, bias=False)
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        maps = self.temporalMerge(l3maps).squeeze(2)
        # return None, None, maps
        return maps
    
class Encoder3D_MMVR(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_MMVR, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.layer1 = nn.Sequential(
            nn.Conv3d(1, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=0.5, mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps.squeeze(2)
    
class Encoder3D_Angle64_noMergev2(nn.Module):
    def __init__(self, cfg):
        super(Encoder3D_Angle64_noMergev2, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.layer1 = nn.Sequential(
            nn.Conv3d(self.numFilters, self.numFilters*2, 3, 1, 1),
            BasicBlock3D(self.numFilters*2, self.numFilters*2, 3, 1, 1),
        )
        self.layer2 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 1, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*2, self.numFilters*4, 3, 1, 1),
            BasicBlock3D(self.numFilters*4, self.numFilters*4, 3, 1, 1),
        )
        self.layer3 = nn.Sequential(
            nn.Upsample(scale_factor=(1, 1, 0.5), mode='trilinear', align_corners=True),
            BasicBlock3D(self.numFilters*4, self.numFilters*8, 3, 1, 1),
            BasicBlock3D(self.numFilters*8, self.numFilters*8, 3, 1, 1),
        )
    
    def forward(self, maps):
        l1maps = self.layer1(maps)
        l2maps = self.layer2(l1maps)
        l3maps = self.layer3(l2maps)
        return l3maps

class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers,
                 norm=None, pe_only_at_begin=False, return_atten_map=False):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.pe_only_at_begin = pe_only_at_begin
        self.return_atten_map = return_atten_map
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        output = src
        atten_maps_list = []
        for layer in self.layers:
            if self.return_atten_map:
                output, att_map = layer(output, src_mask=mask, pos=pos,
                                        src_key_padding_mask=src_key_padding_mask)
                atten_maps_list.append(att_map)
            else:
                output = layer(output, src_mask=mask,  pos=pos,
                               src_key_padding_mask=src_key_padding_mask)

            # only add position embedding to the first atttention layer
            pos = None if self.pe_only_at_begin else pos

        if self.norm is not None:
            output = self.norm(output)

        if self.return_atten_map:
            return output, torch.stack(atten_maps_list)
        else:
            return output


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


class TransformerEncoderLayer(nn.Module):
    """ Modified from https://github.com/facebookresearch/detr/blob/master/models/transformer.py"""

    def __init__(self, cfg, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False, return_atten_map=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before
        self.return_atten_map = return_atten_map
        self.numFilters = cfg.MODEL.numFilters
        self.numKeypoints = cfg.DATASET.numKeypoints

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(src, pos)
        if self.return_atten_map:
            src2, att_map = self.self_attn(q, k, value=src,
                                           attn_mask=src_mask,
                                           key_padding_mask=src_key_padding_mask)
        else:
            src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                                  key_padding_mask=src_key_padding_mask, need_weights=True)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        if self.return_atten_map:
            return src, att_map
        else:
            return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        if self.return_atten_map:
            src2, att_map = self.self_attn(q, k, value=src,
                                           attn_mask=src_mask,
                                           key_padding_mask=src_key_padding_mask)
        else:
            src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                                  key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        
        if self.return_atten_map:
            return src, att_map
        else:
            return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)
    
class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output
    
class TransformerDecoderLayer(nn.Module):

    def __init__(self, cfg, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask, need_weights=True)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask, need_weights=True)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)

class TransformerDecoderLayerOneQuery(nn.Module):

    def __init__(self, cfg, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        # self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        # self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        # q = k = self.with_pos_embed(tgt, query_pos)
        # tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
        #                       key_padding_mask=tgt_key_padding_mask)[0]
        # tgt = tgt + self.dropout1(tgt2)
        # tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)

class TransformerDecoder_9Pose(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos_Spl: Optional[Tensor] = None,
                query_pos_Tmp: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos_Spl=query_pos_Spl, query_pos_Tmp=query_pos_Tmp)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output
    
class TransformerDecoderLayer_9Pose(nn.Module):

    def __init__(self, cfg, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.spatial_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        self.temporal_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)

        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.normSpl = nn.LayerNorm(d_model)
        self.normTmp = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropoutSpl = nn.Dropout(dropout)
        self.dropoutTmp = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos_Spl: Optional[Tensor] = None,
                     query_pos_Tmp: Optional[Tensor] = None):
        # tgt: [b, numGroupFrames, 14, numFilters*8]
        # query_pos_Spl: [14, numFilters*8]
        # query_pos_Tmp: [numGroupFrames, numFilters*8]
        # memory: [b, numGroupFrames*16*64, numFilters*8]
        # pos: [numGroupFrames*16*64, numFilters*8]
        
        # q = k = self.with_pos_embed(tgt, query_pos)
        # tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
        #                       key_padding_mask=tgt_key_padding_mask)[0]
        # tgt = tgt + self.dropout1(tgt2)
        # tgt = self.norm1(tgt)
        b, numGroupFrames, numKeypoints, numFilters = tgt.shape
        # Spatial attention
        tgt = tgt.view(b*numGroupFrames, numKeypoints, numFilters)
        q = k = self.with_pos_embed(tgt, query_pos_Spl)
        tgt2 = self.spatial_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask, need_weights=True)[0]
        tgt = tgt + self.dropoutSpl(tgt2)
        tgt = self.normSpl(tgt)
        # Temporal attention
        tgt = tgt.view(b, numGroupFrames, numKeypoints, numFilters).permute(0, 2, 1, 3).reshape(b*numKeypoints, numGroupFrames, numFilters)
        q = k = self.with_pos_embed(tgt, query_pos_Tmp)
        tgt2 = self.temporal_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask, need_weights=True)[0]
        tgt = tgt + self.dropoutTmp(tgt2)
        tgt = self.normTmp(tgt)
        tgt = tgt.view(b, numKeypoints, numGroupFrames, numFilters).permute(0, 2, 1, 3).reshape(b, numGroupFrames*numKeypoints, numFilters)
        # Cross attention
        query_pos = (query_pos_Spl.unsqueeze(0) + query_pos_Tmp.unsqueeze(1)).view(numGroupFrames*numKeypoints, numFilters)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask, need_weights=True)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt.view(b, numGroupFrames, numKeypoints, numFilters)

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos_Spl: Optional[Tensor] = None,
                    query_pos_Tmp: Optional[Tensor] = None):
        
        raise NotImplementedError("forward_pre not implemented")
    
    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos_Spl: Optional[Tensor] = None,
                query_pos_Tmp: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos_Spl, query_pos_Tmp)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos_Spl, query_pos_Tmp)

class TransformerDecoder_TokenCompression(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False, 
                 reset_param=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate
        
        if reset_param:
            self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output

class Decoder2D_MMVR(nn.Module):
    def __init__(self, cfg):
        super(Decoder2D_MMVR, self).__init__()
        self.numFilters = cfg.MODEL.numFilters
        self.numKeypoints = cfg.DATASET.numKeypoints
        self.decoderLayer2 = nn.Sequential(
            BasicBlock2D_Mick_v2(self.numFilters*8*2, self.numFilters*8, 3, 1, 1),
            BasicBlock2D_Mick_v2(self.numFilters*8, self.numFilters*4, 3, 1, 1),
        )
        self.decoderLayer1 = nn.Sequential(
            nn.Conv2d(self.numFilters*4, self.numKeypoints, 1, 1, 0, bias=False),
        )
    def forward(self, hori_feats, vert_feats):
        # hori_feats: [b, numFilters*8, 64, 64]
        # vert_feats: [b, numFilters*8, 64, 64]
        feats = torch.cat((hori_feats, vert_feats), dim=1)
        feats = self.decoderLayer2(feats)
        feats = self.decoderLayer1(feats)
        return feats

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, dropout=None):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        if dropout is None:
            dropouts = [0] * num_layers
        else:
            dropouts = [dropout] * num_layers
        self.dropouts = nn.ModuleList(nn.Dropout(p) for p in dropouts)

    def forward(self, x):
        for i, (layer, dropout) in enumerate(zip(self.layers, self.dropouts)):
            x = layer(x)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = dropout(x)
        return x