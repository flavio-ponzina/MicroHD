from tqdm import tqdm

import torch
from torch import Tensor
import torch.nn as nn

import torchhd
from torchhd import embeddings
import torchhd.functional as functional
import torchmetrics

from skimage.util import random_noise


class Encoder(nn.Module):
    def __init__(self, dimensions, num_features, levels, quantize=False, bitwidth=16, device='cpu'):
        super(Encoder, self).__init__()
        self.flatten = torch.nn.Flatten()
        self.bitwidth = bitwidth
        self.quantize = quantize
        self.device = device

        # self.embed = embeddings.Projection(num_features, dimensions)#.weight.to(device)
        # self.embed = embeddings.Sinusoid(num_features, dimensions)
        # with torch.no_grad():
        #     self.embed.weight = torch.nn.Parameter(Quantize(self.embed.weight, self.bitwidth, self.device).to(torch.float64).to(device))
        self.base_vectors = embeddings.Random(num_features, dimensions).weight 
        self.levels = embeddings.Level(levels, dimensions)

    def forward(self, x):
        x = self.flatten(x)

        # sample_hv = self.embed(x.float()) # for id-level
        # sample_hv = self.embed(x.double()) # for random projection
        sample_hv = torchhd.bind(self.base_vectors, self.levels(x))
        sample_hv = torchhd.multiset(sample_hv)
        if self.quantize:
            sample_hv = Quantize(sample_hv, self.bitwidth, self.device)
        return sample_hv


class HDClassifier(nn.Module):
    def __init__(self, in_features: int, out_features: int, quantize: bool, bitwidth: int, device=None, dtype=None, requires_grad=False) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super(HDClassifier, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quantize = quantize
        self.bitwidth = bitwidth
        self.device = device
        self.weight = torch.empty((out_features, in_features), **factory_kwargs)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.weight)

    def forward(self, input: Tensor) -> Tensor:
        return functional.cosine_similarity(input, self.weight)


    @torch.no_grad()
    def add(self, InHV: Tensor, target: Tensor, lr: float = 1.0) -> None:
        self.weight.index_add_(0, target, InHV.float(), alpha=lr) #.float()
        if self.quantize:
            self.weight = Quantize(self.weight, self.bitwidth, self.device)

    @torch.no_grad()
    def add_online(self, InHV: Tensor, target: Tensor, lr: float = 1.0) -> None:
        logit = self(InHV)
        pred = logit.argmax(1)
        is_wrong = target != pred
        if is_wrong.sum().item() == 0:
            return
        logit = logit[is_wrong]
        InHV = InHV[is_wrong]
        target = target[is_wrong]
        pred = pred[is_wrong]
        alpha1 = 1.0 - logit.gather(1, target.unsqueeze(1))
        alpha2 = logit.gather(1, pred.unsqueeze(1)) - 1.0
        InHVtarget = lr * alpha1 * InHV.float() # only for random proj
        InHVpred = lr * alpha2 * InHV.float() # only for random proj
        self.weight.index_add_(0, target, InHVtarget)
        self.weight.index_add_(0, pred, InHVpred)
        if self.quantize:
            self.weight = Quantize(self.weight, self.bitwidth, self.device)

    @torch.no_grad()
    def normalize(self, eps=1e-12) -> None:
        norms = self.weight.norm(dim=1, keepdim=True)
        norms.clamp_(min=eps)
        self.weight.div_(norms)

    def extra_repr(self) -> str:
        return "in_features={}, out_features={}".format(
            self.in_features, self.out_features is not None
        )

    def print_weights(self):
        print(torch.min(self.weight), torch.max(self.weight))
    
    """
    Adds Gaussian noise to a tensor.
    Problem: did not satisfy expection of accuracy. 
    """
    def add_gaussian_noise(self, std_dev):
        std_dev *= 100
        noise = std_dev * torch.randn_like(self.weight)
        self.weight = self.weight + noise



class Normalize(object):
    def __call__(self, x):
        x = x.double()
        return ( x - x.mean() ) / x.std()




def Quantize(vectors, bitwidth, device):
    scale = ( torch.max(vectors)-torch.min(vectors))/pow(2,bitwidth)
    maxval = pow(2, bitwidth-1)
    minval = -maxval
    vectors = torch.fake_quantize_per_tensor_affine(vectors, scale, 0, minval, maxval)
    return vectors    


#create add noise param
def CreateClasses(data, model, encode, lr, device):
    with torch.no_grad():
        for samples, labels in tqdm(data, desc="Class creation"):
            # print(samples.shape, samples)
            # input()
        # for samples, labels in data:
            samples = samples.to(device)
            labels = labels.to(device)
            samples_hv = encode(samples)
            model.add(samples_hv, labels, lr)
    return model


def Retrain(data, model, encode, epoch, lr, device):
    with torch.no_grad():
        for samples, labels in tqdm(data, desc="Epoch {}".format(epoch)):
        # for samples, labels in data:  
            samples = samples.to(device)
            labels = labels.to(device)
            samples_hv = encode(samples)
            model.add_online(samples_hv, labels, lr)
    return model


def Evaluate(data, model, encode, num_classes, device):
    accuracy = torchmetrics.Accuracy("multiclass", num_classes=num_classes)
    with torch.no_grad():
        model.normalize()
        for samples, labels in tqdm(data, desc="Testing"):
        # for samples, labels in data:
            samples = samples.to(device)
            samples_hv = encode(samples)
            outputs = model(samples_hv)
            accuracy.update(outputs.cpu(), labels)
        print(f"Testing accuracy of {(accuracy.compute().item() * 100):.3f}%")
    return accuracy.compute().item()

def compute_reqs_proj(InFeat, C, D, Q):
    projection_matrix = InFeat * D * Q
    generated_input_size = D * Q       #this is instead a multi-bit value
    class_vectors_size   = C * D * Q
    encoding_bitops = InFeat * D * Q
    class_generation_bitops = D * C * Q
    mem_size = projection_matrix + generated_input_size + class_vectors_size
    bit_ops  = encoding_bitops + class_generation_bitops
    return mem_size, bit_ops 

def compute_reqs(InFeat, C, L, D, Q):
    base_vectors_size    = InFeat * D  #assume one bit per dimension
    level_vectors_size   = L * D       #assume one bit per dimension
    generated_input_size = D * Q       #this is instead a multi-bit value
    class_vectors_size   = C * D * Q
    encoding_bitops = InFeat * D
    class_generation_bitops = D * C * Q
    mem_size = base_vectors_size + level_vectors_size + generated_input_size + class_vectors_size
    bit_ops  = encoding_bitops + class_generation_bitops
    return mem_size, bit_ops 


def compute_next_params_idx(Lidx, Didx, Qidx): # a binary search can be implemented instead of this linear search
    return Lidx-1, Didx-1, Qidx-1

class binarySearch():
    def __init__(self, l, d, b):
        self.AdmissibleLevels = l
        self.AdmissibleDimensions = d
        self.AdmissibleBitWidths = b
        self.stopL, self.stopD, self.stopQ = False, False, False
        self.lowL, self.lowD, self.LowB = 0, 0, 0
        self.highL, self.highD, self.highB = len(self.AdmissibleLevels)-1, len(self.AdmissibleDimensions)-1, len(self.AdmissibleBitWidths)-1
        self.initIdx()


    def initIdx(self):
        self.currentL_idx = (self.highL + self.lowL) // 2
        self.currentD_idx = (self.highD + self.lowD) // 2
        self.currentQ_idx = (self.highB + self.lowB) // 2


    def update_levelsIdx(self):
        self.currentL_idx = (self.highL + self.lowL) // 2

    def update_dimensionIdx(self):
        self.currentD_idx = (self.highD + self.lowD) // 2

    def update_bitwidthsIdx(self):
        self.currentD_idx = (self.highD + self.lowD) // 2

    #get value of nextIdx to test. This function eliminates the need to backtrack. 
    def getNextIdx(self,  L_opt = False, D_opt = False, Q_opt = False):
        if L_opt is True:
            return self.currentL_idx - 1
        elif D_opt is True:
            return self.currentD_idx - 1 
        elif Q_opt is True:
            return self.currentQ_idx - 1

    #optimization is successful
    def goLeft(self,  L_opt = False, D_opt = False, Q_opt = False):
        if L_opt is True:
            self.highL = self.currentL_idx - 1
            self.update_levelsIdx()
        elif D_opt is True:
            self.highD = self.currentD_idx - 1 
            self.update_dimensionIdx()
        elif Q_opt is True:
            self.highB = self.currentQ_idx - 1
            self.update_bitwidthsIdx()
        
    #optimization is UNsuccessful
    def goRight(self,  L_opt = False, D_opt = False, Q_opt = False):
        if L_opt is True:
            self.lowL = self.currentL_idx + 1
            self.update_levelsIdx()
        elif D_opt is True:
            self.lowD = self.currentD_idx + 1 
            self.update_dimensionIdx()
        elif Q_opt is True:
            self.lowB = self.currentQ_idx + 1
            self.update_bitwidthsIdx()

#should have a check case for when binarysearch is fully done. 