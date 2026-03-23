import sys
import os
import math
import copy
import argparse as ap

import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn as nn

import torchvision
import torchvision.transforms as T
from torchvision.datasets import MNIST, FashionMNIST, CIFAR10

import torchhd
from torchhd.datasets import ISOLET, Connect4, UCIHAR, PAMAP
from torchhd.models import Centroid

from utils import *


parser = ap.ArgumentParser()
parser.add_argument('--dataset', type=str, default="mnist")
parser.add_argument('--epochs', type=int, default=2)
parser.add_argument('--train-batch', type=int, default=100)
parser.add_argument('--test-batch', type=int, default=500)
args = parser.parse_args()

DATASET=args.dataset
EPOCHS=args.epochs
TRAIN_BATCH_SIZE=args.train_batch
TEST_BATCH_SIZE=args.test_batch
LR = 5
QUANTIZE = True

AdmissibleDimensions = [200, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
AdmissibleLevels     = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
AdmissibleBitwidths  = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
drops = [0.005, 0.01, 0.05]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using {} device".format(device))

#load datasets ------------------------------------------------------------------------------    
if DATASET == 'mnist':
    transform = T.ToTensor()
    train_ds = MNIST("../data", train=True, transform=transform, download=True)
    test_ds  = MNIST("../data", train=False, transform=transform, download=True)
    num_features = 784
elif DATASET == 'fashionmnist':
    transform = T.ToTensor()
    train_ds = FashionMNIST("../data", train=True, transform=transform, download=True)
    test_ds  = FashionMNIST("../data", train=False, transform=transform, download=True)
    num_features = 784
elif DATASET == 'cifar10':
    transform = T.ToTensor()
    train_ds = CIFAR10("../data", train=True, transform=transform, download=True)
    test_ds  = CIFAR10("../data", train=False, transform=transform, download=True)
    num_features = 3072
elif DATASET == 'isolet':
    transform = Normalize()
    train_ds = ISOLET("../data", train=True, transform=transform, download=True)
    test_ds  = ISOLET("../data", train=False, transform=transform, download=True)
    num_features = 617
elif DATASET == 'connect4': #not good
    transform = Normalize()
    data = Connect4("../data", transform=transform, download=True)
    train_ds, test_ds = torch.utils.data.random_split(data, lengths=[math.floor(len(data)*0.8), len(data)-math.floor(len(data)*0.8)])
    train_ds = copy.deepcopy(train_ds.dataset)
    test_ds = copy.deepcopy(test_ds.dataset)
    num_features = 42
elif DATASET == 'ucihar':
    transform = Normalize()
    train_ds = UCIHAR("../data", train=True, transform=transform, download=True)
    test_ds  = UCIHAR("../data", train=False, transform=transform, download=True)
    num_features = 561
elif DATASET == 'pamap':
    transform = Normalize()
    data = PAMAP("../data", subjects=[4], transform=transform, download=True)
    train_ds, test_ds = torch.utils.data.random_split(data, lengths=[math.floor(len(data)*0.8), len(data)-math.floor(len(data)*0.8)])
    train_ds = copy.deepcopy(train_ds.dataset)
    test_ds = copy.deepcopy(test_ds.dataset)
    train_ds.targets -= 1
    test_ds.targets -= 1
    found = 0
    for i, (data, target) in enumerate(zip(train_ds.data, train_ds.targets)):
        if(target<6):
            train_ds.data[found] = data
            train_ds.targets[found] = target
            found = found + 1
    train_ds.data = train_ds.data[:found]
    train_ds.targets = train_ds.targets[:found]
    found = 0
    for i, (data, target) in enumerate(zip(test_ds.data, test_ds.targets)):
        if(target<6):
            test_ds.data[found] = data
            test_ds.targets[found] = target
            found = found + 1
    test_ds.data = test_ds.data[:found]
    test_ds.targets = test_ds.targets[:found]
    num_features = 53
train_ld = torch.utils.data.DataLoader(train_ds, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
test_ld  = torch.utils.data.DataLoader(test_ds, batch_size=TEST_BATCH_SIZE, shuffle=False)
num_classes = len(train_ds.classes)
# num_classes = len(train_ds.categories)
#--------------------------------------------------------------------------------------------

encoder = IDLevEncoder(dimensions=AdmissibleDimensions[-1], num_features=num_features, levels=AdmissibleLevels[-1], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[-1], device=device).to(device)
model = HDClassifier(AdmissibleDimensions[-1], num_classes, quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[-1], device=device).to(device)
model = CreateClasses(train_ld, model, encoder, LR, device)

print("Baseline model training...")
BaselineModel = None
BaselineAccuracy = 0
for epoch in range(EPOCHS):
    model = Retrain(train_ld, model, encoder, epoch, LR, device)
    # model.print_weights()
    accuracy = Evaluate(test_ld, model, encoder, num_classes, device)
    if accuracy > BaselineAccuracy:
        BaselineAccuracy = accuracy
        BaselineModel = copy.deepcopy(model)
print("Baseline Accuracy: ", BaselineAccuracy)

# THIS CODE IS FOR ID-LEVEL ENCODING OPTIMIZATION
for drop in drops:
    print("\nOptimizing model for a {} accuracy threshold...".format(drop))
    currentL_idx = len(AdmissibleLevels)-1
    currentD_idx = len(AdmissibleDimensions)-1
    currentQ_idx = len(AdmissibleBitwidths)-1

    lowL_idx = 0
    lowD_idx = 0
    lowQ_idx = 0

    stopL, stopD, stopQ = False, False, False
    BestModel = copy.deepcopy(BaselineModel)
    BestAccuracy = BaselineAccuracy
    InitialMEM, InitialMAC = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])

    while( not (stopL and stopD and stopQ) ):
        PreOptModel = copy.deepcopy(BestModel)
        mem, mac = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])

        nextL_idx = compute_binary_next_idx(lowL_idx, currentL_idx)
        nextD_idx = compute_binary_next_idx(lowD_idx, currentD_idx)
        nextQ_idx = compute_binary_next_idx(lowQ_idx, currentQ_idx)

        if(lowL_idx >= currentL_idx):
            stopL = True
        if(lowD_idx >= currentD_idx):
            stopD = True
        if(lowQ_idx >= currentQ_idx):
            stopQ = True

        memL, macL = compute_reqs(num_features, num_classes, AdmissibleLevels[nextL_idx],    AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])
        memD, macD = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[nextD_idx],    AdmissibleBitwidths[currentQ_idx])
        memQ, macQ = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[nextQ_idx])

        memL_red, macL_red = memL/mem, macL/mac
        memD_red, macD_red = memD/mem, macD/mac
        memQ_red, macQ_red = memQ/mem, macQ/mac
        L_red, D_red, Q_red = memL_red+macL_red, memD_red+macD_red, memQ_red+macQ_red

        if(stopL or nextL_idx == currentL_idx):
            L_red = np.Inf
        if(stopD or nextD_idx == currentD_idx):
            D_red = np.Inf
        if(stopQ or nextQ_idx == currentQ_idx):
            Q_red = np.Inf

        L_opt, D_opt, Q_opt = False, False, False
        if(L_red < D_red):
            if(L_red < Q_red):
                nextD_idx = currentD_idx
                nextQ_idx = currentQ_idx
                L_opt = True
            else:
                nextL_idx = currentL_idx
                nextD_idx = currentD_idx
                Q_opt = True
        else:
            if(D_red < Q_red):
                nextL_idx = currentL_idx
                nextQ_idx = currentQ_idx
                D_opt = True
            else:
                nextL_idx = currentL_idx
                nextD_idx = currentD_idx
                Q_opt = True

        encoder = IDLevEncoder(dimensions=AdmissibleDimensions[nextD_idx], num_features=num_features, levels=AdmissibleLevels[nextL_idx], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[nextQ_idx], device=device).to(device)
        if(nextD_idx != currentD_idx or nextQ_idx != currentQ_idx):
            model = HDClassifier(AdmissibleDimensions[nextD_idx], num_classes, quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[nextQ_idx], device=device).to(device)
        else:
            model = copy.deepcopy(BestModel)

        print("   >>> Testing model with D={}, L={}, and Q={}".format(AdmissibleDimensions[nextD_idx], AdmissibleLevels[nextL_idx], AdmissibleBitwidths[nextQ_idx]))
        model = CreateClasses(train_ld, model, encoder, LR, device)

        successful = False
        for epoch in range(EPOCHS):
            model = Retrain(train_ld, model, encoder, epoch, LR, device)
            accuracy = Evaluate(test_ld, model, encoder, num_classes, device)
            if(BaselineAccuracy - accuracy < drop):
                BestAccuracy = accuracy
                BestModel = copy.deepcopy(model)
                successful = True
                break

        if(L_opt):
            if(successful):
                currentL_idx = nextL_idx
            else:
                lowL_idx = nextL_idx + 1
        elif(D_opt):
            if(successful):
                currentD_idx = nextD_idx
            else:
                lowD_idx = nextD_idx + 1
        else:
            if(successful):
                currentQ_idx = nextQ_idx
            else:
                lowQ_idx = nextQ_idx + 1

        if(not successful):
            BestModel = copy.deepcopy(PreOptModel)

        if(lowL_idx >= currentL_idx):
            stopL = True
        if(lowD_idx >= currentD_idx):
            stopD = True
        if(lowQ_idx >= currentQ_idx):
            stopQ = True

    BestMEM, BestMAC = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])

    print("\nOptimization Results - Drop = {}".format(drop))
    print(" >>> Dimensionality = {}".format(AdmissibleDimensions[currentD_idx]))
    print(" >>> Levels         = {}".format(AdmissibleLevels[currentL_idx]))
    print(" >>> Quantization   = {}".format(AdmissibleBitwidths[currentQ_idx]))
    print(" >>> Base Accuracy  = {}".format(BaselineAccuracy))
    print(" >>> New Accuracy   = {}".format(BestAccuracy))
    print(" >>> MEM results    = {} --> {} ({}%)".format(InitialMEM, BestMEM, (BestMEM/InitialMEM)*100))
    print(" >>> MAC results    = {} --> {} ({}%)".format(InitialMAC, BestMAC, (BestMAC/InitialMAC)*100))