import numpy as np
import torch
import pandas as pd
from torch import nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

class BPNNModel(torch.nn.Module):
    def __init__(self):
        super(BPNNModel, self).__init__()
        self.layer1 = nn.Sequential(nn.Linear(20, 128), nn.ReLU())
        self.layer2 = nn.Sequential(nn.Linear(128, 512), nn.ReLU())
        self.layer3 = nn.Sequential(nn.Linear(512, 1024), nn.ReLU())
        self.layer4 = nn.Sequential(nn.Linear(1024, 512), nn.ReLU())
        self.layer5 = nn.Sequential(nn.Linear(2048, 1024), nn.ReLU())
        self.layer6 = nn.Sequential(nn.Linear(1024, 256), nn.ReLU())
        self.layer7 = nn.Sequential(nn.Linear(512, 1))

    def forward(self, img):
        img = self.layer1(img)
        img = self.layer2(img)
        img = self.layer3(img)
        img = self.layer4(img)
        img = self.layer7(img)
        return img

class BPNNModel1(torch.nn.Module):
    def __init__(self):
        super(BPNNModel1, self).__init__()
        self.layer1 = nn.Sequential(nn.Linear(46, 128), nn.ReLU())
        self.layer2 = nn.Sequential(nn.Linear(128, 512), nn.ReLU())
        self.layer3 = nn.Sequential(nn.Linear(512, 1024), nn.ReLU())
        self.layer4 = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU())
        self.layer5 = nn.Sequential(nn.Linear(2048, 1024), nn.ReLU())
        self.layer6 = nn.Sequential(nn.Linear(1024, 256), nn.ReLU())
        self.layer7 = nn.Sequential(nn.Linear(256, 1))

    def forward(self, img):
        img = self.layer1(img)
        img = self.layer2(img)
        img = self.layer3(img)
        img = self.layer4(img)
        img = self.layer5(img)
        img = self.layer6(img)
        img = self.layer7(img)
        return img

class RNNModel(torch.nn.Module):
    def __init__(self):
        super(RNNModel, self).__init__()
        self.layer1 = nn.Sequential(nn.Linear(3, 128), nn.ReLU())
        self.rnn = nn.RNN(input_size=128,hidden_size=128,num_layers=1,batch_first=True)
        self.layer2 = nn.Sequential(nn.Linear(128, 512), nn.ReLU())
        self.layer3 = nn.Sequential(nn.Linear(512, 1024), nn.ReLU())
        self.layer4 = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU())
        self.layer5 = nn.Sequential(nn.Linear(2048, 1024), nn.ReLU())
        self.layer6 = nn.Sequential(nn.Linear(1024, 256), nn.ReLU())
        self.layer7 = nn.Sequential(nn.Linear(256, 61))

    def forward(self, img):
        img = self.layer1(img)
        img = self.rnn(img)
        img = img[0]
        img = img.view(-1, 128)
        img = self.layer2(img)
        img = self.layer3(img)
        img = self.layer4(img)
        img = self.layer5(img)
        img = self.layer6(img)
        img = self.layer7(img)
        return img

class LSTMModel(torch.nn.Module):
    def __init__(self):
        super(LSTMModel, self).__init__()
        self.layer1 = nn.Sequential(nn.Linear(3, 128), nn.ReLU())
        self.lstm = nn.LSTM(input_size=128,hidden_size=128,num_layers=2,batch_first=True)
        self.layer2 = nn.Sequential(nn.Linear(128, 256), nn.ReLU())
        self.layer3 = nn.Sequential(nn.Linear(256, 512), nn.ReLU())
        self.layer4 = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
        self.layer5 = nn.Sequential(nn.Linear(256, 61), nn.ReLU())
        self.layer6 = nn.Sequential(nn.Linear(61, 91))

    def forward(self, img):
        img = self.layer1(img)
        img = self.lstm(img)
        img = img[0]
        img = img.view(-1, 128)
        img = self.layer2(img)
        img = self.layer3(img)
        img = self.layer4(img)
        img = self.layer5(img)
        return img

class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv2d1 = torch.nn.Conv2d(in_channels=3, out_channels=4, kernel_size=5,padding=2)
        self.conv2d2 = torch.nn.Conv2d(in_channels=4, out_channels=8, kernel_size=5,padding=2)
        self.conv2d3 = torch.nn.Conv2d(in_channels=8, out_channels=16, kernel_size=5,padding=2)
        self.conv2d4 = torch.nn.Conv2d(in_channels=16, out_channels=8, kernel_size=3, padding=1)
        self.conv2d5 = torch.nn.Conv2d(in_channels=8, out_channels=4, kernel_size=3, padding=1)
        self.conv2d6 = torch.nn.Conv2d(in_channels=4, out_channels=2, kernel_size=3, padding=1)
        self.pooling = torch.nn.MaxPool2d((2,2), stride = (2,2))
        self.linear1 = torch.nn.Linear(16*28*28, 160)
        self.linear2 = torch.nn.Linear(160, 320)
        self.linear3 = torch.nn.Linear(18, 20)
        self.linear4 = torch.nn.Linear(320, 640)
        self.linear5 = torch.nn.Linear(640, 320)
        self.linear6 = torch.nn.Linear(320, 160)
        self.linear7 = torch.nn.Linear(15, 15)
        self.linear8 = torch.nn.Linear(15, 15)
        self.linear9 = torch.nn.Linear(160, 20)
        self.BN1 = torch.nn.BatchNorm2d(num_features=4, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN2 = torch.nn.BatchNorm2d(num_features=8, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN3 = torch.nn.BatchNorm2d(num_features=16, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN4 = torch.nn.BatchNorm2d(num_features=8, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN5 = torch.nn.BatchNorm2d(num_features=4, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN6 = torch.nn.BatchNorm2d(num_features=2, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.dropout = torch.nn.Dropout(p=0.2)

    def forward(self, x):
        x = self.conv2d1(x)
        x = self.BN1(x)
        x = F.relu(x)
        x = self.pooling(x)
        y = x
        x = self.conv2d2(x)
        x = self.BN2(x)
        x = F.relu(x)
        x = self.pooling(x)
        y1 = x
        x = self.conv2d3(x)
        x = self.BN3(x)
        x = F.relu(x)
        x = self.pooling(x)
        y2 = x
        x = self.conv2d4(x)
        x = self.BN4(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = self.conv2d5(x)
        x = self.BN5(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = self.conv2d6(x)
        x = self.BN6(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = x.view(x.size(0), -1)
        y3 = x
        x = (self.linear3(x))
        return x, y, y1, y2, y3

class YCNN(torch.nn.Module):
    def __init__(self):
        super(YCNN, self).__init__()
        self.conv2d1 = torch.nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        self.conv2d2 = torch.nn.Conv2d(in_channels=8, out_channels=24, kernel_size=3, padding=1)
        self.conv2d3 = torch.nn.Conv2d(in_channels=24, out_channels=128, kernel_size=3, padding=1)
        self.pooling = torch.nn.MaxPool2d((2, 2), stride=(2, 2))
        self.linear1 = torch.nn.Linear(128 * 2 * 2, 128)  #3*20*20
        self.linear2 = torch.nn.Linear(128, 256)
        self.linear9 = torch.nn.Linear(256, 1)
        self.BN1 = torch.nn.BatchNorm2d(num_features=8, eps=1e-5, momentum=0.1, affine=True,track_running_stats=True)
        self.BN2 = torch.nn.BatchNorm2d(num_features=24, eps=1e-5, momentum=0.1, affine=True,track_running_stats=True)
        self.BN3 = torch.nn.BatchNorm2d(num_features=128, eps=1e-5, momentum=0.1, affine=True,track_running_stats=True)

    def forward(self, x):
        x = self.conv2d1(x)
        x = self.BN1(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = self.conv2d2(x)
        x = self.BN2(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = self.conv2d3(x)
        x = self.BN3(x)
        x = F.relu(x)
        x = self.pooling(x)
        y2 = x
        x = x.view(x.size(0), -1)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = (self.linear9(x))
        return x  , y2

class YCNNA(torch.nn.Module):
    def __init__(self):
        super(YCNNA, self).__init__()
        self.conv2d1 = torch.nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        self.conv2d2 = torch.nn.Conv2d(in_channels=8, out_channels=24, kernel_size=3, padding=1)
        self.conv2d3 = torch.nn.Conv2d(in_channels=24, out_channels=128, kernel_size=3, padding=1)
        self.conv2d4 = torch.nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.conv2d5 = torch.nn.Conv2d(in_channels=8, out_channels=4, kernel_size=3, padding=1)
        self.conv2d6 = torch.nn.Conv2d(in_channels=4, out_channels=2, kernel_size=3, padding=1)
        self.pooling = torch.nn.MaxPool2d((2, 2), stride=(2, 2))
        self.linear1 = torch.nn.Linear(256 * 1 * 1, 512)
        self.linear2 = torch.nn.Linear(512, 1024)
        self.linear3 = torch.nn.Linear(1024, 512)
        self.linear4 = torch.nn.Linear(512, 256)
        self.linear5 = torch.nn.Linear(256, 128)
        self.linear6 = torch.nn.Linear(128, 32)
        self.linear7 = torch.nn.Linear(32, 1)
        self.BN1 = torch.nn.BatchNorm2d(num_features=8, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN2 = torch.nn.BatchNorm2d(num_features=24, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN3 = torch.nn.BatchNorm2d(num_features=128, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN4 = torch.nn.BatchNorm2d(num_features=256, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN5 = torch.nn.BatchNorm2d(num_features=4, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.BN6 = torch.nn.BatchNorm2d(num_features=2, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
        self.dropout = torch.nn.Dropout(p=0.2)
        self.poolingA = torch.nn.AdaptiveMaxPool2d((5,5))

    def forward(self, x):
        x = self.conv2d1(x)
        x = self.BN1(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = self.conv2d2(x)
        x = self.BN2(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = self.conv2d3(x)
        x = self.BN3(x)
        x = F.relu(x)
        x = self.pooling(x)
        x = self.conv2d4(x)
        x = self.BN4(x)
        x = F.relu(x)
        x = self.pooling(x)
        y2 = x
        x = x.view(x.size(0), -1)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        x = F.relu(self.linear4(x))
        x = F.relu(self.linear5(x))
        x = F.relu(self.linear6(x))
        x = (self.linear7(x))
        return x,y2

class BasicBlock(nn.Module):
    channel_expansion = 1  
    def __init__(self, blk_in_channels, blk_mid_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=blk_in_channels,  
                               out_channels=blk_mid_channels,  
                               kernel_size=3,
                               padding=1,
                               stride=stride) 
        self.bn1 = nn.BatchNorm2d(blk_mid_channels)
        self.conv2 = nn.Conv2d(in_channels=blk_mid_channels, 
                               out_channels=blk_mid_channels * self.channel_expansion,  
                               kernel_size=3,
                               padding=1,
                               stride=1) 
        self.bn2 = nn.BatchNorm2d(blk_mid_channels * self.channel_expansion)
        if stride != 1 or blk_in_channels != self.channel_expansion * blk_mid_channels:  
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels=blk_in_channels,
                          out_channels=self.channel_expansion * blk_mid_channels,  
                          kernel_size=1,
                          padding=0,
                          stride=stride),  
                nn.BatchNorm2d(self.channel_expansion * blk_mid_channels)
            )
        else: 
            self.shortcut = nn.Sequential()

    def forward(self, t):
        out = self.conv1(t)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + self.shortcut(t)
        out = F.relu(out)
        return out

class BottleneckBlock(nn.Module):
    channel_expansion = 4  
    def __init__(self, blk_in_channels, blk_mid_channels, stride=1):
        super(BottleneckBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=blk_in_channels, 
                               out_channels=blk_mid_channels,  
                               kernel_size=1,
                               padding=0,
                               stride=1)  
        self.bn1 = nn.BatchNorm2d(blk_mid_channels)
        self.conv2 = nn.Conv2d(in_channels=blk_mid_channels, 
                               out_channels=blk_mid_channels,  
                               kernel_size=3,
                               padding=1,
                               stride=stride) 
        self.bn2 = nn.BatchNorm2d(blk_mid_channels)
        self.conv3 = nn.Conv2d(in_channels=blk_mid_channels,  
                               out_channels=blk_mid_channels * self.channel_expansion, 
                               kernel_size=1,
                               padding=0,
                               stride=1)  
        self.bn3 = nn.BatchNorm2d(blk_mid_channels * self.channel_expansion)
        if stride != 1 or blk_in_channels != blk_mid_channels * self.channel_expansion: 
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels=blk_in_channels,
                          out_channels=blk_mid_channels * self.channel_expansion,  # 变换空间维度
                          kernel_size=1,
                          padding=0,
                          stride=stride),  
                nn.BatchNorm2d(blk_mid_channels * self.channel_expansion)
            )
        else:  
            self.shortcut = nn.Sequential()

    def forward(self, t):
        out = self.conv1(t)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        out = out + self.shortcut(t)
        out = F.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes):
        super(ResNet, self).__init__()
        self.residual_layers = 4 
        self.blk1_in_channels = 32 
        self.blk_mid_channels = [32, 64, 128, 256]  
        self.blk_channels = [self.blk1_in_channels] + self.blk_mid_channels  
        self.blk_stride = [1, 2, 2, 2]  
        self.blk_channel_expansion = block.channel_expansion
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=self.blk_channels[0], kernel_size=3, padding=1, stride=1)
        self.bn1 = nn.BatchNorm2d(self.blk1_in_channels)
        self.layers = nn.Sequential()
        for i in range(self.residual_layers):
            blk_in_channels = self.blk_channels[i] if i == 0 else self.blk_channels[i] * block.channel_expansion
            blk_mid_channels = self.blk_channels[i + 1]
            self.layers.add_module(f"residule_layer{i}",
                                   self._make_layer(block=block,  
                                                    blk_in_channels=blk_in_channels,
                                                    blk_mid_channels=blk_mid_channels,
                                                    num_blocks=num_blocks[i],  
                                                    stride=self.blk_stride[i])
                                   )
        self.linear = nn.Linear(in_features=self.blk_channels[self.residual_layers] * block.channel_expansion, out_features=num_classes)
        self.linear1 = nn.Linear(in_features=256 * 7 * 7, out_features=256)
        self.linear2 = nn.Linear(in_features=256, out_features=128)
        self.linear3 = nn.Linear(in_features=128,out_features=num_classes)
    def _make_layer(self, block, blk_in_channels, blk_mid_channels, num_blocks, stride):
        block_list = []
        stride_list = [stride] + [1] * (num_blocks - 1) 
        for block_idx in range(num_blocks):
            if block_idx != 0:  
                blk_in_channels = blk_mid_channels * block.channel_expansion
            block_list.append(
                block(blk_in_channels=blk_in_channels,
                      blk_mid_channels=blk_mid_channels,
                      stride=stride_list[block_idx])
            )
        return nn.Sequential(*block_list)  
    def forward(self, t):
        out = self.conv1(t)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.layers(out)
        out = F.avg_pool2d(out, 4)  
        out = out.view(out.size(0), -1)
        out = self.linear1(out)
        out = self.linear2(out)
        out = self.linear3(out)
        return out
def ResNet18():
    return ResNet(block=BasicBlock, num_blocks=[2,2,2,2], num_classes=1)


