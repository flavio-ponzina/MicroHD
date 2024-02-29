import sys
import os
import math
import copy
import argparse as ap
import csv

import numpy as np
import matplotlib.pyplot as plt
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





# model.print_weights()
# accuracy = Evaluate(test_ld, model, encoder, num_classes, device)
print("Baseline model training...")


noises = [0.0, 0.05, 0.1, 0.2, 0.5]
accuracies = []
data = {}


encoder = Encoder(dimensions=AdmissibleDimensions[-1], num_features=num_features, levels=AdmissibleLevels[-1], quantize=QUANTIZE, bitwidth=AdmissibleBitwidths[-1], device=device).to(device)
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

#Baseline Model is trained. 
for noise in noises:
    if (BaselineModel is not None):
        newModel = BaselineModel
        newModel.add_gaussian_noise(noise)
        accuracy = Evaluate(test_ld, newModel, encoder, num_classes, device)
        accuracies.append(accuracy)
        data[noise] = accuracy

print(noises)
print(accuracies)

# field names
print("writing data...")
fields = ['noise', 'accuracy']
 
# name of csv file
filename = "noises.csv"
data_rows = [{'noise': noise, 'accuracy': acc} for noise, acc in data.items()]
# writing to csv file
with open(filename, 'w') as csvfile:
    # creating a csv dict writer object
    writer = csv.DictWriter(csvfile, fieldnames=fields)
 
    # writing headers (field names)
    writer.writeheader()
 
    # writing data rows
    writer.writerows(data_rows)

while (True):
    noise_level = input("Noise level: ")


