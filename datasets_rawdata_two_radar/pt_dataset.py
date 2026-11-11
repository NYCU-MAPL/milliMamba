import os
import random
import json
import torch
import cv2
import numpy as np
from PIL import Image
from random import sample
import torch.nn.functional as F
import torch.utils.data as data
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from datasets_rawdata.base import BaseDataset, generateGTAnnot

import yaml
# import pickle5 as pickle
import pickle

def getDataset(phase, cfg, args, random=True):
    return HuPR3D_horivert(phase, cfg, args, random)

def load_pickle_file(filename):
    file = open(filename, 'rb')
    data = pickle.load(file)
    file.close()
    return data

def read_yaml(filename):
    with open(filename, 'r') as stream:
        try:
            return yaml.safe_load(stream)
        except yaml.YAMLError as exc:
            return None


class HuPR3D_horivert(BaseDataset):
    def __init__(self, phase, cfg, args, random=True):
        if phase not in ('train', 'val', 'test'):
            raise ValueError('Invalid phase: {}'.format(phase))
        super(HuPR3D_horivert, self).__init__(phase)
        self.duration = cfg.DATASET.duration # 30 FPS * 60 seconds
        self.numFrames = cfg.DATASET.numFrames
        self.numGroupFrames = cfg.DATASET.numGroupFrames
        self.numChirps = cfg.DATASET.numChirps
        self.r = cfg.DATASET.rangeSize
        self.w = cfg.DATASET.azimuthSize
        self.h = cfg.DATASET.elevationSize
        self.numKeypoints = cfg.DATASET.numKeypoints
        self.sampling_ratio = args.sampling_ratio
        self.dirRoot = cfg.DATASET.dataDir
        self.idxToJoints = cfg.DATASET.idxToJoints
        self.random = random

        generateGTAnnot(cfg, phase)
        self.gtFile = os.path.join(self.dirRoot, '%s_gt.json' % phase)
        self.coco = COCO(self.gtFile)
        self.imageIds = self.coco.getImgIds()
        self.VRDAEPaths_combxy = []
        self.VRDAEPaths_combxz = []
        self.VRDAEPaths = []
        self.VRDAEframes = []
        for name in self.imageIds:
            namestr = '%09d' % name
            # self.VRDAEPaths_combxy.append(os.path.join(self.dirRoot, 'single_%d/combxy/%09d.png'%(int(namestr[:4]), int(namestr[-4:]))))
            # self.VRDAEPaths_combxz.append(os.path.join(self.dirRoot, 'single_%d/combxz/%09d.png'%(int(namestr[:4]), int(namestr[-4:]))))
            # self.VRDAEPaths.append(os.path.join(cfg.DATASET.dataDir,'pointclouds/' + phase + '/single_' + str(int(namestr[:4])) + '.pkl'))
            self.VRDAEframes.append(namestr)    # int(namestr[-4:]))
        self.annots = self._load_coco_keypoint_annotations()
        self.transformFunc = self.getTransformFunc(cfg)

        self.rawdir = cfg.DATASET.rawDataDir

    def evaluateEach(self, loadDir, log_info):
        res_file = os.path.join(loadDir, "%s_results.json"% self.phase)
        anns = json.load(open(res_file))
        coco_dt = self.coco.loadRes(res_file)
        coco_eval = COCOeval(self.coco, coco_dt, 'keypoints')
        coco_eval.params.useSegm = None
        stats_names = ['AP', 'Ap .5', 'AP .75', 'AP (M)', 'AP (L)', 'AR', 'AR .5', 'AR .75', 'AR (M)', 'AR (L)']
        keypoint_list = []
        comet_metrics = dict()
        for i in range(self.numKeypoints):
            coco_eval.evaluate(i)
            coco_eval.accumulate()
            coco_eval.summarize()
            info_str = []
            for ind, name in enumerate(stats_names):
                info_str.append((name, coco_eval.stats[ind]))
                if 'AR' not in name:
                    comet_metrics[f'{self.phase} {self.idxToJoints[i]} {name}'] = round(coco_eval.stats[ind].item(), 7)
            keypoint_list.append(info_str[0][1])
        for i in range(self.numKeypoints):
            print('%s: %.3f' % (self.idxToJoints[i], keypoint_list[i]))

        log_info['experiment'].log_metrics(comet_metrics, epoch=log_info['epoch'])
        return info_str[0][1] # return the value of AP
    
    def evaluate(self, loadDir, log_info):
        res_file = os.path.join(loadDir, "%s_results.json"% self.phase)
        anns = json.load(open(res_file))
        coco_dt = self.coco.loadRes(res_file)
        coco_eval = COCOeval(self.coco, coco_dt, 'keypoints')
        coco_eval.params.useSegm = None
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats_names = ['AP', 'Ap .5', 'AP .75', 'AP (M)', 'AP (L)', 'AR', 'AR .5', 'AR .75', 'AR (M)', 'AR (L)']

        info_str = []
        comet_metrics = dict()
        for ind, name in enumerate(stats_names):
            info_str.append((name, coco_eval.stats[ind]))
            if 'AR' not in name:
                comet_metrics[f'{self.phase} {name}'] = round(coco_eval.stats[ind].item(), 7)
        
        for idx_metric in range(10):
            print("%s:\t%.3f\t"%(info_str[idx_metric][0], info_str[idx_metric][1]), end='')
            if (idx_metric+1) % 5 == 0:
                print()
        log_info['experiment'].log_metrics(comet_metrics, epoch=log_info['epoch'])        
        return info_str[0][1] # return the value of AP

    def _load_coco_keypoint_annotations(self):
        """ ground truth bbox and keypoints """
        gt_db = []
        for index in self.imageIds:
            gt_db.extend(self._load_coco_keypoint_annotation_kernal(index))
        return gt_db

    def _load_coco_keypoint_annotation_kernal(self, index):
        im_ann = self.coco.loadImgs(index)[0]
        annIds = self.coco.getAnnIds(imgIds=index, iscrowd=False)
        objs = self.coco.loadAnns(annIds)
        rec = []
        for obj in objs:
            joints_2d = np.zeros((self.numKeypoints, 2), dtype=float)
            joints_2d_vis = np.zeros((self.numKeypoints, 2), dtype=float)
            for ipt in range(self.numKeypoints):
                joints_2d[ipt, 0] = obj['keypoints'][ipt * 3 + 0]
                joints_2d[ipt, 1] = obj['keypoints'][ipt * 3 + 1]
                t_vis = obj['keypoints'][ipt * 3 + 2]
                if t_vis > 1:
                    t_vis = 1
                joints_2d_vis[ipt, 0] = t_vis
                joints_2d_vis[ipt, 1] = t_vis
            rec.append({
                'joints': joints_2d,
                'joints_vis': joints_2d_vis,
                'bbox': obj['bbox'], # x, y, w, h
                'area': obj['area'],
                'imageId': obj['image_id']
            })
        return rec
    
    def get_str(self, val):
        if len(str(val)) == 4:      
            return str(val)
        elif len(str(val)) == 3:    
            return '0' + str(val)
        elif len(str(val)) == 2:    
            return '00' + str(val)
        elif len(str(val)) == 1:    
            return '000' + str(val)

    def get_grouped_frames(self, frame_id, cnn_group_length, limit):
        seq = frame_id[0:4]
        idx = int(frame_id[4:])

        list_a = list(range(idx-cnn_group_length//2, idx+1+cnn_group_length//2))
        list_b = list_a.copy()
        for i in range(len(list_a)):
            if (list_a[i] < limit[0]) or (list_a[i] >= limit[1]):
                list_b[i] = -1
            else:
                list_b[i] = seq + self.get_str(list_a[i])
        return list_b

    def __getitem__(self, index):
        if self.random:
            index = index * random.randint(1, self.sampling_ratio)
        else:
            index = index * self.sampling_ratio

        frame = self.VRDAEframes[index]
        
        # Group frames ---------------------------------------------------------
        image_real_hori_front_group = np.empty((self.numGroupFrames, 8, 12, 256), dtype=np.int16)
        image_imag_hori_front_group = np.empty((self.numGroupFrames, 8, 12, 256), dtype=np.int16)
        image_real_vert_front_group = np.empty((self.numGroupFrames, 8, 12, 256), dtype=np.int16)
        image_imag_vert_front_group = np.empty((self.numGroupFrames, 8, 12, 256), dtype=np.int16)
        # image_hori_bev_group   = np.zeros((1, self.numGroupFrames, 121, 121))
        # image_vert_front_group = np.zeros((1, self.numGroupFrames, 121, 121))
        # image_vert_bev_group   = np.zeros((1, self.numGroupFrames, 121, 121))
        # I_hori_front = np.zeros((1, 1, 12, 8, 256))
        # Q_hori_front = np.zeros((1, 1, 12, 8, 256))
        # vert_front   = np.zeros((1, 1, 121, 121))
        # if self.phase == "train":
        #     split = [0, 4860]
        # elif self.phase == "val":
        #     # split = [3780, 4320]
        #     split = [4860, 5400]
        # elif self.phase == "test":
        #     # split = [4320, 5400]
        #     split = [0, 5400]
        seq = int(frame[0:4])
        midNo = int(frame[4:])
        dirPathHori = os.path.join(self.rawdir, f'single_{seq}/hori')
        dirPathVert = os.path.join(self.rawdir, f'single_{seq}/vert')
        for t, i in enumerate(range(midNo - self.numGroupFrames//2, midNo + self.numGroupFrames//2 + 1)):
            frameNo = min(max(i, 0), 1799)
            image_real_hori_front_group[t, :, :, :] = np.load(os.path.join(dirPathHori, f'{frameNo:04d}_real.npy'))
            image_imag_hori_front_group[t, :, :, :] = np.load(os.path.join(dirPathHori, f'{frameNo:04d}_imag.npy'))
            image_real_vert_front_group[t, :, :, :] = np.load(os.path.join(dirPathVert, f'{frameNo:04d}_real.npy'))
            image_imag_vert_front_group[t, :, :, :] = np.load(os.path.join(dirPathVert, f'{frameNo:04d}_imag.npy'))

        joints = torch.empty((self.numGroupFrames, self.numKeypoints, 2), dtype=torch.int64)
        area = torch.empty((self.numGroupFrames,), dtype=torch.float32)
        for idx, delta in enumerate(range(-(self.numGroupFrames//2), self.numGroupFrames//2+1)):
            curNo = midNo + delta
            if curNo < 0:
                joints[idx, ...] = torch.LongTensor(self.annots[index-midNo]['joints'])
                area[idx] = self.annots[index-midNo]['area']
            elif curNo >= 1800:
                joints[idx, ...] = torch.LongTensor(self.annots[index+1799-midNo]['joints'])
                area[idx] = self.annots[index+1799-midNo]['area']
            else:
                joints[idx, ...] = torch.LongTensor(self.annots[index+delta]['joints'])
                area[idx] = self.annots[index+delta]['area']

        # joints = torch.LongTensor(self.annots[index]['joints'])
        # if int(frame[4:]) == 0:
        #     joints_prev = torch.zeros_like(joints)
        # else:
        #     joints_prev = torch.LongTensor(self.annots[index-1]['joints'])
        bbox = torch.FloatTensor(self.annots[index]['bbox'])
        # area = self.annots[index]['area']
        imageId = self.annots[index]['imageId']
        
        return {'image_real_hori_front': image_real_hori_front_group, # (9, 8, 12, 256) (frames, chrips, pairs, ADC_samples)
                'image_imag_hori_front': image_imag_hori_front_group,
                'image_real_vert_front': image_real_vert_front_group,
                'image_imag_vert_front': image_imag_vert_front_group,
                # 'image_hori_bev': image_hori_bev_group,
                # 'image_vert_front': image_vert_front_group,
                # 'image_vert_bev': image_vert_bev_group,
                # 'I_hori_front': I_hori_front,
                # 'I_hori_front': Q_hori_front,
                # 'vert_front': vert_front,
                'imageId': imageId,
                'jointsGroup': joints,
                # 'gt_prev': joints_prev,
                'bbox': bbox,
                'area': area}
    
    def __len__(self):
        return len(self.VRDAEframes)//self.sampling_ratio
        return len(self.VRDAEPaths_hori)//self.sampling_ratio