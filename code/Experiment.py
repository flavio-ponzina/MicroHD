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



def generate_initial_tensor(length):
    values = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    indices = torch.randint(0, len(values), (length,))
    return values[indices]

def generate_binary_tensor(length, bitwidth=3):
    return torch.randint(0, 2, (length, bitwidth))

class Noise:
    def __init__(self, tensor):
        self.DIMENSIONS, self.BITWIDTH = tensor.shape
        self.tensor = tensor

        self.mean_1s, self.std_1s = (1.5e3 + 3.5e3) / 2, (3.5e3 - 1.5e3) / (2 * 2.576)
        self.mean_0s, self.std_0s = (5e3 + 50e3) / 2, (50e3 - 5e3) / (2 * 2.576)


    #Using Ohms law for calculation of current. 
    #Using Resistance (Ohm), instead of Conductance. R = 1/C
    #The exp(log-normal) = normal distribution
    #Resistance is distributed normally and is the raw value for the ReRam data
    def get_resistances(self, binary_tensor):
        # Calculate the total number of elements
        total_elements = binary_tensor.numel()

        # Sample new resistances for each element according to binary_tensor
        high_resistances = torch.normal(mean=self.mean_0s, std=self.std_0s, size=binary_tensor.shape).clamp(min=5e3, max=50e3)
        low_resistances = torch.normal(mean=self.mean_1s, std=self.std_1s, size=binary_tensor.shape).clamp(min=1.5e3, max=3.5e3)
        
        # Use binary_tensor as a mask to select from high_resistances or low_resistances
        return torch.where(binary_tensor == 0, high_resistances, low_resistances)


    def get_Amp(self, binary_tensor):
        resistances = self.get_resistances(binary_tensor)
        reciprocals = 1.0 / resistances
        return torch.sum(reciprocals, dim=1)

    def get_max_Amp(self):
        mean_low_resistance = 2.5e3
        reciprocal_of_mean = 1.0 / mean_low_resistance
        return reciprocal_of_mean * self.DIMENSIONS

    def quantize_AMPS_to_binary(self, AMPS, BITWIDTH):
        max_amps = self.get_max_Amp()
        amps_range = max_amps  # Renamed from 'range' to 'amps_range' to avoid conflict with the built-in range() function
        increment = amps_range / (2 ** BITWIDTH - 1)
        result = torch.zeros((AMPS.size(0), BITWIDTH), dtype=torch.int)
        for n in range(AMPS.size(0)):  # Now 'range()' is used correctly as a function
            quant_index = (AMPS[n] / increment).long()
            quant_index = torch.clamp(quant_index, 0, 2 ** BITWIDTH - 1)
            binary_rep = [int(x) for x in format(quant_index.item(), f'0{BITWIDTH}b')]
            result[n] = torch.tensor(binary_rep, dtype=torch.int)
        return result


class Quantize:
    def __init__(self, tensor):
        self.tensor = tensor

    def BinaryToInteger(self, binary_tensor):
        m, bitwidth = binary_tensor.shape
        integer_tensor = torch.zeros(m, dtype=binary_tensor.dtype, device=binary_tensor.device)
        for i in range(bitwidth):
            bit_values = binary_tensor[:, bitwidth - 1 - i] * (2 ** i)
            integer_tensor += bit_values
        return integer_tensor

    def QuantizeToBinary(self, vectors, bitwidth, device):
        vectors = vectors.flatten()  # Ensure this uses the parameter directly
        min_val, max_val = vectors.min(), vectors.max()
        vectors_norm = (vectors - min_val) / (max_val - min_val)
        vectors_scaled = (vectors_norm * (2 ** bitwidth - 1)).long()
        binary_tensor = torch.zeros((vectors.size(0) // bitwidth, bitwidth), dtype=torch.int8, device=device)  # Correct shape calculation
        for i in range(bitwidth):
            bit_mask = 1 << i
            binary_tensor[:, bitwidth - 1 - i] = (vectors_scaled & bit_mask) >> i
        return binary_tensor

    

def inject_noise(weights, bitwidth, device):
    # Initialize an empty tensor to hold all the noise-injected weights
    noise_injected_weights = torch.empty_like(weights)

    # Loop through each tensor in the weights (assuming weights.shape[0] == 26)
    for i in range(weights.shape[0]):
        single_weight = weights[i].unsqueeze(0)  # Extract single tensor and keep it 2D

        # Quantize the extracted tensor
        quant = QuantizeToBinary(single_weight, bitwidth, device)
        print("Quantized binary tensor shape:", quant.shape)

        # Initialize noise based on the single weight
        noise = Noise(single_weight)
        Quant = Quantize(single_weight)
    

        # Apply noise to get amplitudes
        amps = noise.get_Amp(quant)
        
        # Re-quantize the amplitudes to binary
        binary = noise.quantize_AMPS_to_binary(amps, bitwidth)
        
        # Convert binary back to integer tensor
        injected_noise_tensor = Quant.BinaryToInteger(binary)
        
        # Store the processed tensor back in the corresponding position
        noise_injected_weights[i] = injected_noise_tensor.squeeze()

    return noise_injected_weights




def main():
    parser = ap.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--batch', type=int, required=True)
    args = parser.parse_args()

    DATASET = args.dataset
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch
    LR = 5
    QUANTIZE = True

    DIMENSIONS = 10000
    BITWIDTH = 32
    LEVELS = 1024

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using {} device".format(device))

    if DATASET == 'isolet':
        transform = Normalize()
        train_ds = ISOLET("../data", train=True, transform=transform, download=True)
        test_ds = ISOLET("../data", train=False, transform=transform, download=True)
        num_features = 617

    train_ld = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_ld = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    num_classes = len(train_ds.classes)

    encoder = Encoder(dimensions=DIMENSIONS, num_features=num_features, levels=LEVELS, quantize=QUANTIZE, bitwidth=BITWIDTH, device=device).to(device)
    model = HDClassifier(DIMENSIONS, num_classes, quantize=QUANTIZE, bitwidth=BITWIDTH, device=device).to(device)
    model = CreateClasses(train_ld, model, encoder, LR, device)

    print("Baseline model training...")

    #Baseline Accuracy
    BaselineModel = None
    BaselineAccuracy = 0
    for epoch in range(EPOCHS):
        model = Retrain(train_ld, model, encoder, epoch, LR, device)
        accuracy = Evaluate(test_ld, model, encoder, num_classes, device)
        if accuracy > BaselineAccuracy:
            BaselineAccuracy = accuracy
            BaselineModel = copy.deepcopy(model)

    #Inject Noise
    print("Updated model weights with injected noise.")
    model.weight = inject_noise(model.weight, BITWIDTH, device=device)
    
    
    model = Retrain(train_ld, model, encoder, EPOCHS, LR, device)  # You might want to retrain or directly evaluate
    NewAccuracy = Evaluate(test_ld, model, encoder, num_classes, device)
    print(" >>> Base Accuracy  = {}".format(BaselineAccuracy))
    print(" >>> New Accuracy   = {}".format(NewAccuracy))

if __name__ == "__main__":
    main()
