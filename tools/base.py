from comet_ml import Experiment, ExistingExperiment
import os
import json
import torch
import numpy as np
from tqdm import tqdm
import torch.optim as optim
from misc.logger import Logger
import torch.utils.data as data
import torch.nn.functional as F
from misc.losses import LossComputer

class BaseRunner():
    def __init__(self, args, cfg):
        self.device = 'cuda:{}'.format(args.gpuIDs.split(',')[0])
        # self.device='cpu'
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        self.dir = './logs/' + args.dir
        self.visDir = './visualization/' + args.visDir
        self.args = args
        self.cfg = cfg
        self.heatmapSize = self.width = self.height = self.cfg.DATASET.heatmapSize
        self.imgSize = self.cfg.DATASET.imgSize
        if isinstance(self.imgSize, int):
            self.imgWidth = self.imgHeight = self.imgSize
        else:
            self.imgWidth, self.imgHeight = self.imgSize
        self.numKeypoints = self.cfg.DATASET.numKeypoints
        self.dimsWidthHeight = (self.width, self.height)
        self.start_epoch = 0
        self.numFrames = self.cfg.DATASET.numFrames
        self.F = self.cfg.DATASET.numGroupFrames
        self.imgHeatmapRatio = np.array(self.cfg.DATASET.imgSize) / np.array(self.cfg.DATASET.heatmapSize)
        self.aspectRatio = self.imgWidth * 1.0 / self.imgHeight
        self.pixel_std = 200

    def initialize(self, LR, additionalParams=None):
        self.lossComputer = LossComputer(self.cfg, self.device)
        self.logger = Logger()
        if not os.path.isdir(self.dir):
            os.mkdir(self.dir)
        if not os.path.isdir(self.visDir):
            os.mkdir(self.visDir)
        if not self.args.eval:
            print('==========>Train set size:', len(self.trainLoader))
        print('==========>Test set size:', len(self.testLoader))

        params = list(self.model.parameters())
        if additionalParams is not None:
            params += list(additionalParams.parameters())

        if self.cfg.TRAINING.optimizer == 'sgd':
            self.optimizer = optim.SGD(params, lr=LR, momentum=0.9, weight_decay=self.cfg.TRAINING.weightDecay)
        elif self.cfg.TRAINING.optimizer == 'adam':
            self.optimizer = optim.Adam(params, lr=LR, betas=(0.9, 0.999), weight_decay=self.cfg.TRAINING.weightDecay)
        else:
            raise NotImplementedError('Invalid optimizer')
        
        if self.cfg.TRAINING.scheduler == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.cfg.TRAINING.epoches)
        elif self.cfg.TRAINING.scheduler == 'linear':
            self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer, 1, 0.1, self.cfg.TRAINING.epoches//2)
        elif self.cfg.TRAINING.scheduler is None:
            self.scheduler = None
        else:
            raise NotImplementedError('Invalid scheduler')
        
        print('optimizer:', self.optimizer)
        print('scheduler:', self.scheduler)

        if self.cfg.EXPERIMENT.resume_experiment_key is not None:
            self.experiment = ExistingExperiment(
                api_key=self.cfg.EXPERIMENT.api_key,
                experiment_key=self.cfg.EXPERIMENT.resume_experiment_key,
                project_name=self.cfg.EXPERIMENT.project_name,
                workspace=self.cfg.EXPERIMENT.workspace,
            )
        else:
            self.experiment = Experiment(
                api_key=self.cfg.EXPERIMENT.api_key,
                project_name=self.cfg.EXPERIMENT.project_name,
                workspace=self.cfg.EXPERIMENT.workspace,
            )
        self.experiment.set_name(self.cfg.EXPERIMENT.name)

        self.experiment.log_parameters(vars(self.args))
        
        self.experiment.log_code(file_name='./config/'+self.args.config)
        self.experiment.log_code(file_name='./tools/run.py')
        self.experiment.log_code(file_name='./tools/base.py')
        self.experiment.log_code(file_name='./datasets_rawdata_two_radar/pt_dataset.py')
        self.experiment.log_code(file_name='./datasets_rawdata/pt_dataset.py')
        self.experiment.log_code(file_name='./models_mamba_encoder/layers.py')
        self.experiment.log_code(file_name='./models_mamba_encoder/networks_rawradar_3DFFT.py')
        self.experiment.log_code(file_name='./models_mamba_encoder/networks_1_rawradar_3DFFT.py')

    def _xywh2cs(self, x, y, w, h):
        center = np.zeros((2), dtype=np.float32)
        center[0] = x + w * 0.5
        center[1] = y + h * 0.5

        if w > self.aspectRatio * h:
            h = w * 1.0 / self.aspectRatio
        elif w < self.aspectRatio * h:
            w = h * self.aspectRatio
        scale = np.array(
            [w * 1.0 / self.pixel_std, h * 1.0 / self.pixel_std],
            dtype=np.float32)
        if center[0] != -1:
            scale = scale * 1.25

        return center, scale

    def adjustLR(self, epoch):
        if epoch < self.cfg.TRAINING.warmupEpoch:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= self.cfg.TRAINING.warmupGrowth
        else:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= self.cfg.TRAINING.lrDecay


    def saveModelWeight(self, epoch, acc):
        saveGroup = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'accuracy': self.logger.showBestAP(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
        }
        if self.logger.isBestAccAP(acc):
            saveGroup['accuracy'] = self.logger.showBestAP()
            print('==========>Save the best model...')
            torch.save(saveGroup, os.path.join(self.dir, 'model_best.pth'))

        print('==========>Save the latest model...')
        torch.save(saveGroup, os.path.join(self.dir, 'checkpoint.pth'))
        if epoch % 5 == 0:
            torch.save(saveGroup, os.path.join(self.dir, 'checkpoint_%d.pth'%epoch))

    def saveCheckpoint(self, epoch):
        saveGroup = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'accuracy': self.logger.showAcc(mode='best'),
        }
        print('==========>Save the latest model...')
        torch.save(saveGroup, os.path.join(self.dir, 'checkpoint_%d.pth' % epoch))
        
    def saveLosslist(self, epoch, loss_list, mode):
        with open(os.path.join(self.dir,'%s_loss_list_%d.json'%(mode, epoch)), 'w') as fp:
            json.dump(loss_list, fp)
    
    def loadModelWeight(self, mode):
        checkpoint = os.path.join(self.dir, '%s.pth'%mode)
        if os.path.isdir(self.dir) and os.path.exists(checkpoint):
            checkpoint = torch.load(checkpoint)
            if not list(checkpoint['model_state_dict'].keys())[0].startswith('module.'):
                modified_state_dict = {'module.'+k: v for k, v in checkpoint['model_state_dict'].items()}
            else:
                modified_state_dict = checkpoint['model_state_dict']
            self.model.load_state_dict(modified_state_dict, strict=True)
            # self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            if not self.args.eval:
                if not self.args.pretrained: #self.args.pretrained_encoder:
                    print('==========>Load the previous optimizer')
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    if self.scheduler is not None:
                        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    self.start_epoch = checkpoint['epoch']+1
                    # self.logger.updateBestAcc(checkpoint['accuracy'])
                    if checkpoint['accuracy'] is not None and self.logger.isBestAccAP(checkpoint['accuracy']):
                        print('==========>Load the previous BestAP: ', self.logger.showBestAP())
                    else:
                        print('==========>Failed to load the BestAP')
                else:
                    print('==========>Load a new optimizer')
                
            print('==========>Load the model weight from %s, saved at epoch %d' %(self.dir, checkpoint['epoch']))
        elif self.args.eval:
            checkpoint = torch.load(os.path.join(self.dir, 'checkpoint.pth'))
            if not list(checkpoint['model_state_dict'].keys())[0].startswith('module.'):
                modified_state_dict = {'module.'+k: v for k, v in checkpoint['model_state_dict'].items()}
            else:
                modified_state_dict = checkpoint['model_state_dict']
            self.model.load_state_dict(modified_state_dict, strict=False)
            print('==========>Load the model weight from %s, saved at epoch %d' %(self.dir, checkpoint['epoch']))
        else:
            print('==========>Train the model from scratch')

    # def saveKeypoints(self, savePreds, preds, image_id, predHeatmap=None):
        
    #     visidx = np.ones((len(preds), self.numKeypoints, 1))
    #     preds = np.concatenate((preds, visidx), axis=2)
    #     predsigma = np.zeros((len(preds), self.numKeypoints))
        
    #     for j in range(len(preds)):
    #         block = {}
    #         #center, scale = self._xywh2cs(bbox[j][0], bbox[j][1], bbox[j][2] - bbox[j][0], bbox[j][3] - bbox[j][1])
    #         # center, scale = self._xywh2cs(bbox[j][0], bbox[j][1], bbox[j][2], bbox[j][3])
    #         block["category_id"] = 1
    #         # block["center"] = center.tolist()
    #         block["image_id"] = image_id[j].item()
    #         # block["scale"] = scale.tolist()
    #         block["score"] = 1.0
    #         block["keypoints"] = preds[j].reshape(self.numKeypoints*3).tolist()
    #         if predHeatmap is not None:
    #             for kpts in range(self.numKeypoints):
    #                 predsigma[j, kpts] = predHeatmap[j, kpts].var().item() * self.heatmapSize
    #             block["sigma"] = predsigma[j].tolist()
    #         block_copy = block.copy()
    #         savePreds.append(block_copy)

    #     return savePreds
    def saveKeypoints(self, savePreds, preds, bbox, image_id, predHeatmap=None):
        
        visidx = np.ones((len(preds), self.numKeypoints, 1))
        preds = np.concatenate((preds, visidx), axis=2)
        predsigma = np.zeros((len(preds), self.numKeypoints))
        
        for j in range(len(preds)):
            block = {}
            #center, scale = self._xywh2cs(bbox[j][0], bbox[j][1], bbox[j][2] - bbox[j][0], bbox[j][3] - bbox[j][1])
            center, scale = self._xywh2cs(bbox[j][0], bbox[j][1], bbox[j][2], bbox[j][3])
            block["category_id"] = 1
            block["center"] = center.tolist()
            block["image_id"] = image_id[j].item()
            block["scale"] = scale.tolist()
            block["score"] = 1.0
            block["keypoints"] = preds[j].reshape(self.numKeypoints*3).tolist()
            if predHeatmap is not None:
                for kpts in range(self.numKeypoints):
                    predsigma[j, kpts] = predHeatmap[j, kpts].var().item() * self.heatmapSize
                block["sigma"] = predsigma[j].tolist()
            block_copy = block.copy()
            savePreds.append(block_copy)

        return savePreds

    def writeKeypoints(self, preds):
        if self.args.evaluateOnTrain:
            predFile = os.path.join(self.dir, "train_results.json")
        elif self.args.evaluateOnVal or not self.args.eval:
            predFile = os.path.join(self.dir, "val_results.json")
        else:
            predFile = os.path.join(self.dir, "test_results.json")
        with open(predFile, 'w') as fp:
            json.dump(preds, fp)

    def eval(self, visualization=True, isTest=False):#should set batch size = 1
        pass
    
    def train(self):
        pass
