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
parser.add_argument('--dataset', type=str, required=True)
parser.add_argument('--epochs', type=int, required=True)
parser.add_argument('--batch', type=int, required=True)
args = parser.parse_args()

DATASET=args.dataset
EPOCHS=args.epochs
BATCH_SIZE=args.batch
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
train_ld = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_ld  = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
num_classes = len(train_ds.classes)
# num_classes = len(train_ds.categories)
#--------------------------------------------------------------------------------------------
#BLOCK 1
#initilize Encoder and model

encoder = Encoder(dimensions=AdmissibleDimensions[-1], num_features=num_features, levels=AdmissibleLevels[-1], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[-1], device=device).to(device)
model = HDClassifier(AdmissibleDimensions[-1], num_classes, quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[-1], device=device).to(device)

#change to "add noise"
model = CreateClasses(train_ld, model, encoder, LR, device)

# model.print_weights()
# accuracy = Evaluate(test_ld, model, encoder, num_classes, device)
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



# THIS CODE IS FOR PROJECTION ENCODING OPTIMIZATION
# for drop in drops:
#     print("\nOptimizing model for a {} accuracy threshold...".format(drop))
#     currentD_idx = len(AdmissibleDimensions)-1
#     currentQ_idx = len(AdmissibleBitwidths)-1
#     stopD, stopQ = False, False
#     BestModel = copy.deepcopy(BaselineModel)
#     InitialMEM, InitialMAC = compute_reqs_proj(num_features, num_classes, AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])

#     while( not (stopD and stopQ) ):
#         PreOptModel = copy.deepcopy(BestModel)
#         mem, mac = compute_reqs_proj(num_features, num_classes, AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])
#         _, nextD_idx, nextQ_idx = compute_next_params_idx(0, currentD_idx, currentQ_idx)
#         memD, macD = compute_reqs_proj(num_features, num_classes, AdmissibleDimensions[nextD_idx],    AdmissibleBitwidths[currentQ_idx])
#         memQ, macQ = compute_reqs_proj(num_features, num_classes, AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[nextQ_idx])
#         memD_red, macD_red = memD/mem, macD/mac
#         memQ_red, macQ_red = memQ/mem, macQ/mac
#         D_red, Q_red = memD_red+macD_red, memQ_red+macQ_red
#         if(stopD):
#             D_red = np.Inf
#         if(stopQ):
#             Q_red = np.Inf
#         D_opt, Q_opt = False, False
#         if(D_red < Q_red):
#             nextQ_idx = currentQ_idx
#             D_opt = True
#         else:
#             nextD_idx = currentD_idx
#             Q_opt = True

#         encoder = Encoder(dimensions=AdmissibleDimensions[nextD_idx], num_features=num_features, levels=AdmissibleLevels[0], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[nextQ_idx], device=device).to(device)
#         if(nextD_idx != currentD_idx):
#             model = HDClassifier(AdmissibleDimensions[nextD_idx], num_classes, quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[nextQ_idx], device=device).to(device)
#         else:
#             model = copy.deepcopy(BestModel)
#         # print("   >>> Testing model with D={}, L={}, and Q={}".format(AdmissibleDimensions[nextD_idx], AdmissibleLevels[nextL_idx], AdmissibleBitwidths[nextQ_idx]))
#         model = CreateClasses(train_ld, model, encoder, LR, device)
#         # TestAccuracy = Evaluate(test_ld, TestModel, TestEncoder, accuracy, device)
#         # print("   >>> Retraining...")
#         successful = False
#         for epoch in range(EPOCHS):
#             model = Retrain(train_ld, model, encoder, epoch, LR, device)
#             accuracy = Evaluate(test_ld, model, encoder, num_classes, device)
#             if(BaselineAccuracy - accuracy < drop):
#                 BestAccuracy = accuracy
#                 BestModel = copy.deepcopy(model)
#                 successful = True
#                 break
#         currentD_idx = nextD_idx
#         currentQ_idx = nextQ_idx
#         if(not successful):
#             if(D_opt):
#                 stopD = True
#                 currentD_idx = currentD_idx + 1
#             else:
#                 stopQ = True
#                 currentQ_idx = currentQ_idx + 1
#             BestModel =copy.deepcopy(PreOptModel)
#         else:
#             if(currentD_idx == 0):
#                 stopD = True
#             if(currentQ_idx == 0):
#                 stopQ = True

#     BestMEM, BestMAC = compute_reqs_proj(num_features, num_classes, AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])

#     print("\nOptimization Results - Drop = {}", drop)
#     print(" >>> Dimensionality = {}".format(AdmissibleDimensions[currentD_idx]))
#     print(" >>> Quantization   = {}".format(AdmissibleBitwidths[currentQ_idx]))
#     print(" >>> Base Accuracy  = {}".format(BaselineAccuracy))
#     print(" >>> New Accuracy   = {}".format(BestAccuracy))
#     print(" >>> MEM results    = {} --> {} ({}%)".format(InitialMEM, BestMEM, (BestMEM/InitialMEM)*100))
#     print(" >>> MAC results    = {} --> {} ({}%)".format(InitialMAC, BestMAC, (BestMAC/InitialMAC)*100))




# THIS CODE IS FOR ID-LEVEL ENCODING OPTIMIZATION

for drop in drops:
    print("\nOptimizing model for a {} accuracy threshold...".format(drop))

    #binary search. 
    bs = binarySearch(AdmissibleLevels, AdmissibleDimensions, AdmissibleBitwidths)

    #idx is already initiated. 

    # currentL_idx = len(AdmissibleLevels)-1
    # currentD_idx = len(AdmissibleDimensions)-1
    # currentQ_idx = len(AdmissibleBitwidths)-1


    # stopL, stopD, stopQ = False, False, False
    BestModel = copy.deepcopy(BaselineModel)
    InitialMEM, InitialMAC = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])
    # while( not (stopL and stopD and stopQ) ):
    while( not (bs.stopL and bs.stopD and bs.stopQ) ):

        PreOptModel = copy.deepcopy(BestModel)
        mem, mac = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])
        
        #index is already initialized. 

        # nextL_idx, nextD_idx, nextQ_idx = compute_next_params_idx(currentL_idx, currentD_idx, currentQ_idx) #idx -- 

        # memL, macL = compute_reqs(num_features, num_classes, AdmissibleLevels[nextL_idx],    AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])
        # memD, macD = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[nextD_idx],    AdmissibleBitwidths[currentQ_idx])
        # memQ, macQ = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[nextQ_idx])
        

        memL, macL = compute_reqs(num_features, num_classes, AdmissibleLevels[bs.getNextIdx(L_opt=True)],    AdmissibleDimensions[bs.currentD_idx], AdmissibleBitwidths[bs.currentQ_idx])
        memD, macD = compute_reqs(num_features, num_classes, AdmissibleLevels[bs.currentL_idx], AdmissibleDimensions[bs.getNextIdx(D_opt=True)],    AdmissibleBitwidths[bs.currentQ_idx])
        memQ, macQ = compute_reqs(num_features, num_classes, AdmissibleLevels[bs.currentL_idx], AdmissibleDimensions[bs.currentD_idx], AdmissibleBitwidths[bs.getNextIdx(Q_opt=True)])

        memL_red, macL_red = memL/mem, macL/mac
        memD_red, macD_red = memD/mem, macD/mac
        memQ_red, macQ_red = memQ/mem, macQ/mac
        #not sure this is the best way of measuring improvement by summing them up. 
        L_red, D_red, Q_red = memL_red+macL_red, memD_red+macD_red, memQ_red+macQ_red

        compute_reqs = [L_red, D_red, Q_red]
        compute_reqs.sort()


        if(stopL):
            L_red = np.Inf
        if(stopD):
            D_red = np.Inf
        if(stopQ):
            Q_red = np.Inf
        L_opt, D_opt, Q_opt = False, False, False

        #determine which hyperparameter is optimized. 
        #logic might not be true...
        #GREEDY ALGORITHM

        #no need to backtrack.. because self.currentidx is not changed.

        #ATTENTION. 
        #sort list instead....

        model = copy.deepcopy(BestModel)
        if(L_red < D_red):
            if(L_red < Q_red):
                # nextD_idx = currentD_idx #backtrack idx
                # nextQ_idx = currentQ_idx #backtrack idx
                L_opt = True
                encoder = Encoder(dimensions=AdmissibleDimensions[bs.currentD_idx], num_features=num_features, levels=AdmissibleLevels[bs.getNextIdx(L_opt=True)], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[bs.currentQ_idx], device=device).to(device)
            else:
                # nextL_idx = currentL_idx #backtrack idx
                # nextD_idx = currentD_idx #backtrack idx
                Q_opt = True
                encoder = Encoder(dimensions=AdmissibleDimensions[bs.currentD_idx], num_features=num_features, levels=AdmissibleLevels[bs.currentL_idx], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[bs.getNextIdx(Q_opt=True)], device=device).to(device)

        else:
            if(D_red < Q_red):
                # nextL_idx = currentL_idx #backtrack idx
                # nextQ_idx = currentQ_idx #backtrack idx
                D_opt = True
                encoder = Encoder(dimensions=AdmissibleDimensions[bs.getNextIdx(D_opt=True)], num_features=num_features, levels=AdmissibleLevels[bs.currentL_idx], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[bs.currentQ_idx], device=device).to(device)
                model = HDClassifier(AdmissibleDimensions[bs.getNextIdx(D_opt=True)], num_classes, quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[bs.currentQ_idx], device=device).to(device)

            else:
                # nextL_idx = currentL_idx #backtrack idx
                # nextD_idx = currentD_idx #backtrack idx
                Q_opt = True
                encoder = Encoder(dimensions=AdmissibleDimensions[bs.currentD_idx], num_features=num_features, levels=AdmissibleLevels[bs.currentL_idx], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[bs.getNextIdx(Q_opt=True)], device=device).to(device)


        #inputting tuned parameters. 
        # encoder = Encoder(dimensions=AdmissibleDimensions[nextD_idx], num_features=num_features, levels=AdmissibleLevels[nextL_idx], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[nextQ_idx], device=device).to(device)
        #if dimensions are changed?
        # # if(nextD_idx != currentD_idx):
        #     model = HDClassifier(AdmissibleDimensions[nextD_idx], num_classes, quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[nextQ_idx], device=device).to(device)
        # else:
        #     model = copy.deepcopy(BestModel)
        print("   >>> Testing model with D={}, L={}, and Q={}".format(AdmissibleDimensions[nextD_idx], AdmissibleLevels[nextL_idx], AdmissibleBitwidths[nextQ_idx]))
        


        #add noise!
        # model = CreateClasses(train_ld, model, encoder, LR, device)

        model = CreateClasses(train_ld, model, encoder, LR, device, 0.1) #noise = 0.1

        # TestAccuracy = Evaluate(test_ld, TestModel, TestEncoder, accuracy, device)
        # print("   >>> Retraining...")
        successful = False

        #---------------------------------------------------------------
        #BLOCK 4
        # Evaluating whether model has satisfied accuracy drop limit

        #ERROR????
        #maybe instead, find best accuracy instead of just accepting under drop??
        for epoch in range(EPOCHS):
            model = Retrain(train_ld, model, encoder, epoch, LR, device)
            accuracy = Evaluate(test_ld, model, encoder, num_classes, device)
            if(BaselineAccuracy - accuracy < drop):
                BestAccuracy = accuracy #best accuracy is NOT tracked??
                BestModel = copy.deepcopy(model)
                successful = True
                break

        # currentL_idx = nextL_idx
        # currentD_idx = nextD_idx
        # currentQ_idx = nextQ_idx


        #if Level is optimized, but not successful --> Backtrack idx
        
        #stop doesn't make sense, because we could always go back up in dimensions...
        if(not successful):
            #stop one of the parameters tuning
            if(L_opt):  
                # bs.stopL = True 
                # currentL_idx = currentL_idx + 1
                bs.goRight(L_opt=True)
            elif(D_opt):
                # bs.stopD = True
                currentD_idx = currentD_idx + 1
            else:
                # bs.stopQ = True
                currentQ_idx = currentQ_idx + 1
            BestModel =copy.deepcopy(PreOptModel)
        else:
            #passed accuracy control
            pass

            #reached the end
            # if(currentL_idx == 0):
            #     stopL = True
            # if(currentD_idx == 0):
            #     stopD = True
            # if(currentQ_idx == 0):
            #     stopQ = True

    BestMEM, BestMAC = compute_reqs(num_features, num_classes, AdmissibleLevels[currentL_idx], AdmissibleDimensions[currentD_idx], AdmissibleBitwidths[currentQ_idx])

    print("\nOptimization Results - Drop = {}", drop)
    print(" >>> Dimensionality = {}".format(AdmissibleDimensions[currentD_idx]))
    print(" >>> Levels         = {}".format(AdmissibleLevels[currentL_idx]))
    print(" >>> Quantization   = {}".format(AdmissibleBitwidths[currentQ_idx]))
    print(" >>> Base Accuracy  = {}".format(BaselineAccuracy))
    print(" >>> New Accuracy   = {}".format(BestAccuracy))
    print(" >>> MEM results    = {} --> {} ({}%)".format(InitialMEM, BestMEM, (BestMEM/InitialMEM)*100))
    print(" >>> MAC results    = {} --> {} ({}%)".format(InitialMAC, BestMAC, (BestMAC/InitialMAC)*100))