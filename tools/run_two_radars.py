from comet_ml import Experiment
import os
import torch
import numpy as np
from models_mamba_encoder import HuPRNet_rawradar_3DFFT
from misc import plotHumanPose
from misc.losses import LossComputer
from datasets_rawdata_two_radar import getDataset
import torch.utils.data as data
from tools.base import BaseRunner

import gc

def normalize_to_neg_one_to_one(pose, cfg, scale):
    pose = (pose.clone() / cfg.DATASET.heatmapSize) * 2 - 1
    return pose * scale

def unnormalize_to_global(pose, cfg, scale, normParams=None):
    pose = pose.clone() / scale
    return (pose.cpu().numpy() + 1) / 2 * cfg.DATASET.heatmapSize

class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class Runner(BaseRunner):
    def __init__(self, args, cfg):
        super(Runner, self).__init__(args, cfg)
        
        assert not (args.evaluateOnTrain and args.evaluateOnVal), 'Cannot test on both training and validation sets'    
        
        self.trainLoader = [0] # an empty loader

        if not args.eval:
            self.trainSet = getDataset('train', cfg, args)
            self.trainLoader = data.DataLoader(self.trainSet,
                                  self.cfg.TRAINING.batchSize,
                                  shuffle=True,
                                  num_workers=cfg.SETUP.numWorkers)
            if getattr(self.trainSet, "coco", None) is not None:
                self.testSet = getDataset('val', cfg, args)
            else:
                self.testSet = getDataset('test', cfg, args)
        elif args.evaluateOnTrain:
            self.testSet = getDataset('train', cfg, args)
        elif args.evaluateOnVal:
            self.testSet = getDataset('val', cfg, args)
        else:
            self.testSet = getDataset('test', cfg, args)

        self.testLoader = data.DataLoader(self.testSet, 
                                self.cfg.TEST.batchSize,
                                shuffle=False,
                                num_workers=cfg.SETUP.numWorkers)
        self.model = HuPRNet_rawradar_3DFFT(self.cfg)
        self.model.to(self.device)
        # =================================================================================================
        # fix the weight of the fourier layer
        for name, param in self.model.named_parameters():
            if 'fourier' in name:
                param.requires_grad = False
        # =================================================================================================

        self.model = torch.nn.DataParallel(self.model, device_ids=list(map(int, args.gpuIDs.split(','))))
        
        self.stepSize = len(self.trainLoader) * self.cfg.TRAINING.warmupEpoch
        LR = self.cfg.TRAINING.lr if self.cfg.TRAINING.warmupEpoch == -1 else self.cfg.TRAINING.lr / (self.cfg.TRAINING.warmupGrowth ** self.stepSize)
        self.initialize(LR)
        self.beta = 0.0

        self.lossComputer_9pose = LossComputer(cfg, self.device)
        self.velocityMSE = torch.nn.MSELoss()
    
    def eval(self, visualization=True, epoch=-1):
        self.model.eval()
        self.logger.clear(len(self.testLoader.dataset))
        savePreds = []
        middleFrameNo = self.cfg.DATASET.numGroupFrames // 2
        for idx, batch in enumerate(self.testLoader):
            keypoints = batch['jointsGroup'][:, middleFrameNo, ...]
            bbox = batch['bbox']
            area = batch['area'][:, middleFrameNo]
            imageId = batch.get('imageId', None)
            env = batch.get('env', None)
            with torch.no_grad():
                hori_real = batch['image_real_hori_front'].float().to(self.device)
                hori_imag = batch['image_imag_hori_front'].float().to(self.device)
                vert_real = batch['image_real_vert_front'].float().to(self.device)
                vert_imag = batch['image_imag_vert_front'].float().to(self.device)
                
                model_output = self.model(hori_real=hori_real,
                                          hori_imag=hori_imag,
                                          vert_real=vert_real,
                                          vert_imag=vert_imag)
                preds = model_output['keypos'][:, middleFrameNo, ...]

                del hori_real, hori_imag, vert_real, vert_imag

                loss, loss2, preds, gt = self.lossComputer.computeLoss(preds, keypoints, area)
                
                self.logger.display(loss, loss2, None, keypoints.shape[0], epoch)
                if visualization:
                    plotHumanPose(preds*self.imgHeatmapRatio*2, self.cfg, 
                                  self.visDir, imageId, None)
                    # for drawing GT
                    # plotHumanPose(gts*self.imgHeatmapRatio, self.cfg, 
                    #               self.visDir, imageId, None)

            self.saveKeypoints(savePreds, preds*self.imgHeatmapRatio, bbox, imageId)

            # DEBUG
            # break

        self.writeKeypoints(savePreds)
        if self.args.keypoints:
            accAP = self.testSet.evaluateEach(self.dir, log_info={'experiment': self.experiment, 'epoch': epoch})
        accAP = self.testSet.evaluate(self.dir, log_info={'experiment': self.experiment, 'epoch': epoch})
        gc.collect()
        return accAP
    
    def writeJointAndFeatures(self, preds: np.ndarray, features: torch.Tensor | None, imageId: np.ndarray):
        features = features.cpu().numpy()
        for i in range(len(preds)):
            namestr = '%09d'%imageId[i].item()
            jointDir = os.path.join(self.saveJointDir, 'single_%d'%int(namestr[:4]))
            os.makedirs(jointDir, exist_ok=True)
            np.save(os.path.join(jointDir, '%04d.npy'%int(namestr[-4:])), preds[i])
            
            if features is None:
                continue
            featDir = os.path.join(self.saveFeatDir, 'single_%d'%int(namestr[:4]))
            os.makedirs(featDir, exist_ok=True)
            np.save(os.path.join(featDir, '%04d.npy'%int(namestr[-4:])), features[i])
    
    def train(self):
        model_param = filter(lambda p: p.requires_grad, self.model.parameters())
        params = sum(p.numel() for p in model_param)
        print('Trainable params:', params)
        
        non_trainable_params = sum(p.numel() for p in self.model.parameters() if not p.requires_grad)
        print('Non-trainable params:', non_trainable_params)
        
        for epoch in range(self.start_epoch, self.cfg.TRAINING.epoches):
            self.model.train()
            self.logger.clear(len(self.trainLoader.dataset))
            epochLoss = AverageMeter()
            epochLoss2 = AverageMeter()
            for idxBatch, batch in enumerate(self.trainLoader):
                self.optimizer.zero_grad()
                keypoints = batch['jointsGroup'].float() # [B, T, J, 2]
                area = batch['area']
                b = keypoints.shape[0]
                keypoints_velocity = keypoints[:, 1:, ...] - keypoints[:, :-1, ...] # [B, T-1, J, 2]
                keypoints = torch.flatten(keypoints, start_dim=0, end_dim=1)
                area = torch.flatten(area)
                hori_real = batch['image_real_hori_front'].float().to(self.device)
                hori_imag = batch['image_imag_hori_front'].float().to(self.device)
                vert_real = batch['image_real_vert_front'].float().to(self.device)
                vert_imag = batch['image_imag_vert_front'].float().to(self.device)
                model_output = self.model(hori_real=hori_real,
                                        hori_imag=hori_imag,
                                        vert_real=vert_real,
                                        vert_imag=vert_imag
                                        )
                
                preds = model_output['keypos'] # [B, T, J, 2]
                preds_velocity = preds[:, 1:, ...] - preds[:, :-1, ...] # [B, T-1, J, 2]
                preds = torch.flatten(preds, start_dim=0, end_dim=1)
                loss, _, _, _ = self.lossComputer_9pose.computeLoss(preds, keypoints, area)
                loss2 = 0.05 * self.velocityMSE(preds_velocity, keypoints_velocity.to(self.device))
                (loss+loss2).backward()
                self.optimizer.step()                    
                self.logger.display(loss, loss2, None, b, epoch)

                del hori_real, hori_imag

                epochLoss.update(loss.item(), b)
                epochLoss2.update(loss2.item(), b)

                # DEBUG
                # break

                # if idxBatch % self.cfg.TRAINING.lrDecayIter == 0: #200 == 0:
                #     self.adjustLR(epoch)
                # loss_list.append(loss.item())
                
            if self.scheduler is not None:
                self.scheduler.step()

            self.experiment.log_metric("trn loss", epochLoss.avg, epoch=epoch)
            self.experiment.log_metric("trn loss2", epochLoss2.avg, epoch=epoch)

            gc.collect()

            accAP = self.eval(visualization=False, epoch=epoch)
            self.saveModelWeight(epoch, accAP)