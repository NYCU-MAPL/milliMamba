import numpy as np
import time
from memory_profiler import memory_usage

class RadarObject():
    def __init__(self):
        # self.numADCSamples = cfg.DATASET.numADCSamples
        # self.adcRatio = cfg.DATASET.adcRatio
        self.numADCSamples = 256
        self.adcRatio = 4
        self.numAngleBins = self.numADCSamples//self.adcRatio
        # self.numEleBins = cfg.DATASET.numEleBins
        # self.numRX = cfg.DATASET.numRX
        # self.numTX = cfg.DATASET.numTX
        self.numEleBins = 8
        self.numRX = 4
        self.numTX = 3
        # self.numChirp = 64 * 3
        # self.idxProcChirp = 64
        # TODO: num of chirps
        # self.numChirp = 128 * 3
        # self.idxProcChirp = 128
        # self.idxProcChirp = cfg.DATASET.idxProcChirp
        # self.numChirp = self.idxProcChirp * self.numTX
        self.idxProcChirp = 8
        self.numChirp = self.idxProcChirp * self.numTX
        # self.numGroupChirp = 4
        # TODO: numGroupChirp
        # self.numGroupChirp = 16
        # self.numGroupChirp = cfg.DATASET.numGroupChirp
        self.numGroupChirp = 1

        # self.numADCSamplesstart = cfg.DATASET.numADCSamplesstart
        # self.numADCSamplesProc = cfg.DATASET.numADCSamplesProc  
        self.numADCSamplesstart = 255
        self.numADCSamplesProc = 256 

        self.outputdim = (self.idxProcChirp//self.numGroupChirp, self.numADCSamplesProc, self.numAngleBins, self.numEleBins)

    def generateHeatmap3(self, frame):
        # frame: (4, 128*3, 256)

        # horizontal
        dataRadar = np.zeros((self.numRX*2, self.idxProcChirp, self.numADCSamples), dtype='complex_')
        # vertical
        dataRadar2 = np.zeros((self.numRX, self.idxProcChirp, self.numADCSamples), dtype='complex_')

        # Process radar data with TDM-MIMO

        # Use slicing to process radar data with TDM-MIMO
        idxChirp = np.arange(self.numChirp)
        # 012
        # dataRadar[:self.numRX] = frame[:, idxChirp[idxChirp % 3 == 0]]
        # dataRadar2 = frame[:, idxChirp[idxChirp % 3 == 1]]
        # dataRadar[self.numRX:] = frame[:, idxChirp[idxChirp % 3 == 2]]
        # 021
        dataRadar[:self.numRX] = frame[:, idxChirp[idxChirp % 3 == 0]]
        dataRadar2 = frame[:, idxChirp[idxChirp % 3 == 2]]
        dataRadar[self.numRX:] = frame[:, idxChirp[idxChirp % 3 == 1]]

        # step1: clutter removal
        mean = dataRadar.mean(1, keepdims=True)
        dataRadar = dataRadar - mean
        mean = dataRadar2.mean(1, keepdims=True)
        dataRadar2 = dataRadar2 - mean

        # step2: range-doppler FFT
        dataRadar = np.fft.fft2(dataRadar, axes=(-2, -1))
        dataRadar2 = np.fft.fft2(dataRadar2, axes=(-2, -1))
        # step3: angle FFT
        padding = ((0, self.numAngleBins - dataRadar.shape[0]), (0,0), (0,0))
        dataRadar = np.pad(dataRadar, padding, mode='constant')
        padding2 = ((2, self.numAngleBins - 4 - 2), (0,0), (0,0))
        dataRadar2 = np.pad(dataRadar2, padding2, mode='constant')
        dataMerge = np.stack((dataRadar, dataRadar2))
        paddingEle = ((0, self.numEleBins - dataMerge.shape[0]), (0,0), (0,0), (0,0))
        dataMerge = np.pad(dataMerge, paddingEle, mode='constant')
        
        dataMerge[:, 2:6, :, :] = np.fft.fft(dataMerge[:, 2:6, :, :], axis=0)
        dataMerge = np.fft.fft(dataMerge, axis=1)
                

        # TODO: choose area of ADCSamples
        # dataTemp = dataMerge[:, :, :, np.arange(94, 30, -1)]
        # dataTemp = dataMerge[:, :, :, np.arange(124, 60, -1)]
        # dataTemp = dataMerge[:, :, :, :]
        dataTemp = dataMerge[:, :, :, np.arange(self.numADCSamplesstart, self.numADCSamplesstart-self.numADCSamplesProc, -1)]
        dataTemp = np.fft.fftshift(dataTemp, axes=2) # (Ele, TxRx, chirps, ADCSample)

        # Select specific velocity information
        chirpPad = self.idxProcChirp // self.numGroupChirp
        midPoint = self.idxProcChirp // 2
        selectedChirps = np.arange(midPoint - chirpPad // 2, midPoint + chirpPad // 2)

        # Post-process and permute data
        dataTemp = np.transpose(dataTemp[:, :, selectedChirps, :], (2, 3, 1, 0)) # (chirps, ADCSample, TxRx, Ele)
        dataTemp = np.fft.fftshift(dataTemp, axes=(2, 3,))
        dataFFTGroup = np.flip(dataTemp, axis=(2, 3,))

        return dataFFTGroup

def run_fft(hori_data):
    hori_data = np.fft.fftn(hori_data, s=(hori_data.shape[2], hori_data.shape[0], 64), axes=(2, 0, 1))
    hori_data = np.fft.fftshift(hori_data, axes=(1, 0))
    return hori_data

# def run_fft_v2():
#     real, imag = np.ones((8, 12, 256), dtype=np.float32), np.ones((8, 12, 256), dtype=np.float32)
#     hori_data = real + 1j * imag
#     hori_data = np.fft.fftn(hori_data, s=(hori_data.shape[2], hori_data.shape[0], 64), axes=(2, 0, 1))
#     hori_data = np.fft.fftshift(hori_data, axes=(1, 0))
#     # return hori_data

rng = np.random.default_rng(42)

real, imag = rng.random((8, 12, 256)).astype(np.float32), rng.random((8, 12, 256)).astype(np.float32)
# real, imag = rng.random((4, 8*3, 256)).astype(np.float32), rng.random((4, 8*3, 256)).astype(np.float32)
hori_data = real + 1j * imag
# print(hori_data.dtype)

# 開始計時
start_time = time.perf_counter()

_ = run_fft(hori_data)

# 結束計時
end_time = time.perf_counter()
print(f"3D FFT Execution Time: {end_time - start_time:.6f} seconds")

# 開始計時
radarobject = RadarObject()
start_time = time.perf_counter()

_ = radarobject.generateHeatmap3(hori_data)

# 結束計時
end_time = time.perf_counter()
print(f"4D FFT Execution Time: {end_time - start_time:.6f} seconds")

mem_usage = memory_usage((run_fft, (hori_data,)), interval=0.01, max_iterations=1)
print(f"Peak memory usage for 3D FFT: {max(mem_usage) - min(mem_usage):.6f} MB")

# mem_usage_v2 = memory_usage((run_fft_v2,), interval=0.01, max_iterations=1)
# print(f"Peak memory usage (v2): {max(mem_usage_v2) - min(mem_usage_v2):.6f} MB")
# print()

radarobject = RadarObject()
mem_usage_4D = memory_usage((radarobject.generateHeatmap3, (hori_data,)), interval=0.01, max_iterations=1)
print(f"Peak memory usage for 4D FFT: {max(mem_usage_4D) - min(mem_usage_4D):.6f} MB")