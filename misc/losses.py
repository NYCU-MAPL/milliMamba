import torch
import numpy as np
import torch.nn as nn
from math import sqrt, pi, log
import torch.nn.functional as F
from misc import get_max_preds, generateTarget


class LossComputer():
    def __init__(self, cfg, device):
        self.device = device
        self.cfg = cfg
        self.numFrames = self.cfg.DATASET.numFrames
        self.numGroupFrames = self.cfg.DATASET.numGroupFrames
        self.numKeypoints = self.cfg.DATASET.numKeypoints
        self.heatmapSize = self.width = self.height = self.cfg.DATASET.heatmapSize
        self.imgSize = self.imgWidth = self.imgHeight = self.cfg.DATASET.imgSize
        self.lossDecay = self.cfg.TRAINING.lossDecay
        self.alpha = 0.0
        self.beta = 1.0
        self.bce = nn.BCELoss()
        self.mse = nn.MSELoss()
        # self.ki = (np.array([1.07, .87, .89, 1.07, .87, .89, 1., 1., .79, .72, .62, .79, .72, .62])/10.0)**2 # HuPR
        self.ki = (np.array([.89, .87, 1.07, 1.07, .87, .89, 1., 1., .62, .72, .79, .79, .72, .62])/10.0)**2 # new
    
    def computeOks(self, preds, gt, area):
        # kpt_oks_sigmas = np.array([1.07, .87, .89, 1.07, .87, .89, 1., 1., .79, .72, .62, .79, .72, .62])/10.0
        # oks_ki = 2*kpt_oks_sigmas
        dist = torch.pow(preds - gt, 2)
        loss = dist[:,:,0]+dist[:,:,1]  
        # batch = preds.shape[0]
        # total_loss = 0
        # loss = np.array([loss[i] /2 /area[i] /self.ki for i in range(len(area))])
        # total_loss = np.sum(np.sum(-(np.exp(-loss)-1), axis=1))
        loss = torch.stack([loss[i] /2 /area[i] /torch.tensor(self.ki).to(loss.device) for i in range(area.size(0))])
        # loss = torch.mean(torch.sum(-(torch.exp(-loss)-1), dim=1))
        loss = torch.mean(torch.sum(loss, dim=1))
        return loss

    def computeLoss(self, preds, gt, area):
        b = gt.size(0)
        heatmaps = torch.zeros((b, self.numKeypoints, self.height, self.width))
        gtKpts = torch.zeros((b, self.numKeypoints, 2))
        for i in range(len(gt)):
            heatmap, gtKpt = generateTarget(gt[i], self.numKeypoints, self.heatmapSize, self.imgSize)
            heatmaps[i, :] = torch.tensor(heatmap)
            gtKpts[i] = torch.tensor(gtKpt)
        # preds, preds2 = preds      
        # loss1 = self.computeBCESingleFrame(preds.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        # preds = preds.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        # preds = preds.reshape(-1, self.numKeypoints, 2)
        # preds = preds.permute(0, 2, 1, 3).reshape(-1, self.numKeypoints, 2)
        # loss2 = self.computeBCESingleFrame(preds2.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        # preds2 = preds2.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        # if self.alpha < 1.0:
        #     self.alpha += self.lossDecay
        #     self.beta -= self.lossDecay
        # if self.lossDecay != -1:
        #     loss = self.alpha * loss1 + self.beta * loss2
        # else:
        #     loss = loss1 + loss2
        # pred2d, _ = get_max_preds(preds2.detach().cpu().numpy())
        del gt
        gt2d, _ = get_max_preds(heatmaps.detach().cpu().numpy())
        loss = self.computeOks(preds, torch.from_numpy(gt2d).to(preds.device), area.to(preds.device))
        # loss1 = self.computeOks(preds, torch.from_numpy(gt2d).to(preds.device), area.to(preds.device))
        # loss2 = self.computeOks(preds2, torch.from_numpy(gt2d).to(preds.device), area.to(preds.device))
        # loss = loss1*3 + loss2
        # loss = self.computeMSESingleFrame(preds, torch.from_numpy(gt2d))
        # return torch.tensor(loss, requires_grad=True), None, preds.detach().cpu().numpy(), gt2d
        return loss, None, preds.detach().cpu().numpy(), gt2d

    def computeBCESingleFrame(self, preds, gt):
        loss = self.bce(preds, gt.to(preds.device))
        return loss
    
    def computeMSESingleFrame(self, preds, gt, *args):
        loss = self.mse(preds, gt.to(preds.device))
        return loss, None, None, None
    
class LossComputerHuPR():
    def __init__(self, cfg, device):
        self.device = device
        self.cfg = cfg
        self.numFrames = self.cfg.DATASET.numFrames
        self.numGroupFrames = self.cfg.DATASET.numGroupFrames
        self.numKeypoints = self.cfg.DATASET.numKeypoints
        self.heatmapSize = self.width = self.height = self.cfg.DATASET.heatmapSize
        self.imgSize = self.imgWidth = self.imgHeight = self.cfg.DATASET.imgSize
        self.lossDecay = self.cfg.TRAINING.lossDecay
        self.alpha = 0.0
        self.beta = 1.0
        self.bce = nn.BCELoss()
    
    def computeLoss(self, preds, gt):
        b = gt.size(0)
        heatmaps = torch.zeros((b, self.numKeypoints, self.height, self.width))
        gtKpts = torch.zeros((b, self.numKeypoints, 2))
        for i in range(len(gt)):
            heatmap, gtKpt = generateTarget(gt[i], self.numKeypoints, self.heatmapSize, self.imgSize)
            heatmaps[i, :] = torch.tensor(heatmap)
            gtKpts[i] = torch.tensor(gtKpt)
        preds, preds2 = preds      
        loss1 = self.computeBCESingleFrame(preds.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        preds = preds.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        loss2 = self.computeBCESingleFrame(preds2.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        preds2 = preds2.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        if self.alpha < 1.0:
            self.alpha += self.lossDecay
            self.beta -= self.lossDecay
        if self.lossDecay != -1:
            loss = self.alpha * loss1 + self.beta * loss2
        else:
            loss = loss1 + loss2
        pred2d, _ = get_max_preds(preds2.detach().cpu().numpy())
        gt2d, _ = get_max_preds(heatmaps.detach().cpu().numpy())
        return loss, loss2, pred2d, gt2d

    def computeBCESingleFrame(self, preds, gt):
        loss = self.bce(preds, gt.to(self.device))
        return loss
    
class LossComputerMMVR_BCE():
    def __init__(self, cfg, device):
        self.device = device
        self.cfg = cfg
        self.numFrames = self.cfg.DATASET.numFrames
        self.numGroupFrames = self.cfg.DATASET.numGroupFrames
        self.numKeypoints = self.cfg.DATASET.numKeypoints
        # self.heatmapSize = self.width = self.height = self.cfg.DATASET.heatmapSize
        # self.imgSize = self.imgWidth = self.imgHeight = self.cfg.DATASET.imgSize
        self.heatmapSize = self.cfg.DATASET.heatmapSize
        if isinstance(self.heatmapSize, (list, tuple)):
            self.width, self.height = self.heatmapSize
        else:
            self.width = self.height = self.heatmapSize
        self.imgSize = self.cfg.DATASET.imgSize
        # self.lossDecay = self.cfg.TRAINING.lossDecay
        # self.alpha = 0.0
        # self.beta = 1.0
        self.bce = nn.BCELoss()
    
    def computeLoss(self, preds, gt):
        b = gt.size(0)
        heatmaps = torch.zeros((b, self.numKeypoints, self.height, self.width))
        gtKpts = torch.zeros((b, self.numKeypoints, 2))
        for i in range(len(gt)):
            heatmap, gtKpt = generateTarget(gt[i], self.numKeypoints, self.heatmapSize, self.imgSize)
            heatmaps[i, :] = torch.tensor(heatmap)
            gtKpts[i] = torch.tensor(gtKpt)
        # preds, preds2 = preds      
        # loss1 = self.computeBCESingleFrame(preds.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        loss = self.computeBCESingleFrame(preds, heatmaps)
        # preds = preds.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        # loss2 = self.computeBCESingleFrame(preds2.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        # preds2 = preds2.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        # if self.alpha < 1.0:
        #     self.alpha += self.lossDecay
        #     self.beta -= self.lossDecay
        # if self.lossDecay != -1:
        #     loss = self.alpha * loss1 + self.beta * loss2
        # else:
        #     loss = loss1 + loss2
        # pred2d, _ = get_max_preds(preds2.detach().cpu().numpy())
        pred2d, _ = get_max_preds(preds.detach().cpu().numpy())
        gt2d, _ = get_max_preds(heatmaps.detach().cpu().numpy())
        return loss, None, pred2d, gt2d

    def computeBCESingleFrame(self, preds, gt):
        loss = self.bce(preds, gt.to(self.device))
        return loss
    
class LossComputerMMVR():
    def __init__(self, cfg, device):
        self.device = device
        self.cfg = cfg
        self.numFrames = self.cfg.DATASET.numFrames
        self.numGroupFrames = self.cfg.DATASET.numGroupFrames
        self.numKeypoints = self.cfg.DATASET.numKeypoints
        self.heatmapSize = self.cfg.DATASET.heatmapSize
        self.imgSize = self.cfg.DATASET.imgSize

        ### TransHuPR ###
        # if isinstance(self.heatmapSize, (list, tuple)):
        #     self.width, self.height = self.heatmapSize
        # else:
        #     self.width = self.height = self.heatmapSize
        ### TransHuPR ###
        
        ### float gt (64,64)###
        heatmap_wh = torch.tensor([self.heatmapSize, self.heatmapSize], dtype=torch.float32) if isinstance(self.heatmapSize, int) else torch.tensor(self.heatmapSize, dtype=torch.float32)
        img_wh = torch.tensor([self.imgSize, self.imgSize], dtype=torch.float32) if isinstance(self.imgSize, int) else torch.tensor(self.imgSize, dtype=torch.float32)
        self.feat_stride = img_wh / heatmap_wh
        ### float gt (64,64)###

        ### float gt 0-1 ###
        # self.feat_stride = torch.tensor([640.0, 480.0], dtype=torch.float32)
        ### float gt 0-1 ###
        
        self.lossDecay = self.cfg.TRAINING.lossDecay
        self.alpha = 0.0
        self.beta = 1.0
        self.bce = nn.BCELoss()
        self.mse = nn.MSELoss()
        # self.ki = (np.array([1.07, .87, .89, 1.07, .87, .89, 1., 1., .79, .72, .62, .79, .72, .62])/10.0)**2 # HuPR
        # self.ki = (np.array([.89, .87, 1.07, 1.07, .87, .89, 1., 1., .62, .72, .79, .79, .72, .62])/10.0)**2 # new
        self.ki = (np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72,
                             .62, .62, 1.07, 1.07, .87, .87, .89, .89])/10.0)**2 # MMVR
    
    def computeOks(self, preds, gt, area):
        # kpt_oks_sigmas = np.array([1.07, .87, .89, 1.07, .87, .89, 1., 1., .79, .72, .62, .79, .72, .62])/10.0
        # oks_ki = 2*kpt_oks_sigmas
        dist = torch.pow(preds - gt, 2)
        loss = dist[:,:,0]+dist[:,:,1]  
        # batch = preds.shape[0]
        # total_loss = 0
        # loss = np.array([loss[i] /2 /area[i] /self.ki for i in range(len(area))])
        # total_loss = np.sum(np.sum(-(np.exp(-loss)-1), axis=1))
        loss = torch.stack([loss[i] /2 /area[i] /torch.tensor(self.ki).to(loss.device) for i in range(area.size(0))])
        # loss = torch.mean(torch.sum(-(torch.exp(-loss)-1), dim=1))
        loss = torch.mean(torch.sum(loss, dim=1))
        return loss

    def computeLoss(self, preds, gt, area):
        ### TransHuPR ###
        # TODO: Why?
        # b = gt.size(0)
        # heatmaps = torch.zeros((b, self.numKeypoints, self.height, self.width))
        # gtKpts = torch.zeros((b, self.numKeypoints, 2))
        # for i in range(len(gt)):
        #     heatmap, gtKpt = generateTarget(gt[i], self.numKeypoints, self.heatmapSize, self.imgSize)
        #     heatmaps[i, :] = torch.tensor(heatmap)
        #     gtKpts[i] = torch.tensor(gtKpt)
        # gt2d, _ = get_max_preds(heatmaps.detach().cpu().numpy())
        # loss = self.computeOks(preds, torch.from_numpy(gt2d).to(preds.device), area.to(preds.device))
        # return loss, None, preds.detach().cpu().numpy(), gt2d
        ### TransHuPR ###

        # preds, preds2 = preds      
        # loss1 = self.computeBCESingleFrame(preds.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        # preds = preds.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        # preds = preds.reshape(-1, self.numKeypoints, 2)
        # preds = preds.permute(0, 2, 1, 3).reshape(-1, self.numKeypoints, 2)
        # loss2 = self.computeBCESingleFrame(preds2.view(-1, self.numKeypoints, self.height, self.width), heatmaps)
        # preds2 = preds2.permute(0, 2, 1, 3, 4).reshape(-1, self.numKeypoints, self.height, self.width)
        # if self.alpha < 1.0:
        #     self.alpha += self.lossDecay
        #     self.beta -= self.lossDecay
        # if self.lossDecay != -1:
        #     loss = self.alpha * loss1 + self.beta * loss2
        # else:
        #     loss = loss1 + loss2
        # pred2d, _ = get_max_preds(preds2.detach().cpu().numpy())
        # del gt
        
        
        # loss1 = self.computeOks(preds, torch.from_numpy(gt2d).to(preds.device), area.to(preds.device))
        # loss2 = self.computeOks(preds2, torch.from_numpy(gt2d).to(preds.device), area.to(preds.device))
        # loss = loss1*3 + loss2
        # loss = self.computeMSESingleFrame(preds, torch.from_numpy(gt2d))
        # return torch.tensor(loss, requires_grad=True), None, preds.detach().cpu().numpy(), gt2d
        # return loss, None, preds.detach().cpu().numpy(), gt2d

        ### float gt ###
        loss = self.computeOks(preds, (gt/self.feat_stride).to(preds.device), area.to(preds.device))
        return loss, None, preds.detach().cpu().numpy(), gt
        ### float gt ###

    def computeBCESingleFrame(self, preds, gt):
        loss = self.bce(preds, gt.to(preds.device))
        return loss
    
    def computeMSESingleFrame(self, preds, gt, *args):
        loss = self.mse(preds, gt.to(preds.device))
        return loss, None, None, None