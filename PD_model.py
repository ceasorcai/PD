import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def maxpool_3d1():
    pool = nn.MaxPool3d(kernel_size=1, stride=1, padding=0)
    return pool

def maxpool_3d2():
    pool = nn.MaxPool3d(kernel_size=2, stride=2, padding=0)#
    return pool

def conv_block_3dd(in_dim, out_dim,kernel_size,stride):
    model = nn.Sequential(
        nn.Conv3d(in_dim,out_dim, kernel_size=kernel_size, stride=stride, padding=1),
        nn.InstanceNorm3d(out_dim,affine=False),
        nn.LeakyReLU(inplace=True)
    )
    return model

class PD_class_Net2(nn.Module):
    def __init__(self,in_dim,out_dim):
        super(PD_class_Net2,self).__init__()
        self.in_dim=in_dim
        self.out_dim=out_dim
        self.level1_Dim=64
        self.level3_Dim=128
        self.level5_Dim=256
        self.conv_3d1=conv_block_3dd(self.in_dim,16,3,1)
        self.pool1=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.conv_3d2=conv_block_3dd(16,32,3,1)
        self.pool2=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.conv_3d3=conv_block_3dd(32,64,3,1)
        self.pool3=nn.MaxPool3d(kernel_size=2,stride=2,padding=0)
        #self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc=nn.Sequential(
            nn.Dropout(0.2),
            nn.Flatten(),
            nn.ReLU(),
            nn.Linear(16000, 512),  # 1124864,512;106496,512
            nn.Sigmoid(),
            nn.ReLU(),
            nn.Linear(512, 64),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self,x):#[10,40,80]
        conv1=self.conv_3d1(x)
        pool1=self.pool1(conv1)#[10,20,40]
        #print(pool1.shape)
        conv2=self.conv_3d2(pool1)
        pool2=self.pool2(conv2)
        #print(pool2.shape)#[10,10,20]
        conv3=self.conv_3d3(pool2)
        pool3=self.pool3(conv3)#[5,5,10]
        #print(pool3.shape)
        #x = pool3.view(pool3.size(0), -1)
        x=pool3
        #x=pool3.view(-1,16000)
        #print(x.shape)
        out=self.fc(x)#[[-0.3055,-0.2215]]
        return out

class PD_reg_Net2(nn.Module):
    def __init__(self,in_dim,out_dim):
        super(PD_reg_Net2,self).__init__()
        self.in_dim=in_dim
        self.out_dim=out_dim
        self.level1_Dim=64
        self.level3_Dim=128
        self.level5_Dim=256
        self.conv_3d1=conv_block_3dd(self.in_dim,16,3,1)
        self.pool1=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.conv_3d2=conv_block_3dd(16,32,3,1)
        self.pool2=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.conv_3d3=conv_block_3dd(32,64,3,1)
        self.pool3=nn.MaxPool3d(kernel_size=2,stride=2,padding=0)
        #self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc=nn.Sequential(
            nn.Dropout(0.2),
            nn.Flatten(),
            nn.ReLU(),
            nn.Linear(16000, 512),  # 1124864,512;106496,512
            nn.Sigmoid(),
            nn.ReLU(),
            nn.Linear(512, 64),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self,x):#[10,40,80]
        conv1=self.conv_3d1(x)
        pool1=self.pool1(conv1)#[10,20,40]
        #print(pool1.shape)
        conv2=self.conv_3d2(pool1)
        pool2=self.pool2(conv2)
        #print(pool2.shape)#[10,10,20]
        conv3=self.conv_3d3(pool2)
        pool3=self.pool3(conv3)#[5,5,10]
        #print(pool3.shape)
        #x = pool3.view(pool3.size(0), -1)
        x=pool3
        #x=pool3.view(-1,16000)
        #print(x.shape)
        out=self.fc(x)#[[-0.3055,-0.2215]]
        out=torch.sigmoid(out)
        return out

class PD_all_Net2(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(PD_all_Net2, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.level1_Dim = 64
        self.level3_Dim = 128
        self.level5_Dim = 256
        self.conv_3d1 = conv_block_3dd(self.in_dim, 16, 3, 1)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2), padding=0)
        self.conv_3d2 = conv_block_3dd(16, 32, 3, 1)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2), padding=0)
        self.conv_3d3 = conv_block_3dd(32, 64, 3, 1)
        self.pool3 = nn.MaxPool3d(kernel_size=2, stride=2, padding=0)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc1 = nn.Sequential(
            nn.Dropout(0.2),
            nn.Flatten(),
            nn.ReLU(),
            nn.Linear(16000, 512),  # 1124864,512;106496,512
            nn.Sigmoid(),
            nn.ReLU(),
            nn.Linear(512, 64),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )
        self.fc2 = nn.Sequential(
            nn.Dropout(0.2),
            nn.Flatten(),
            nn.ReLU(),
            nn.Linear(16000, 512),  # 1124864,512;106496,512
            nn.Sigmoid(),
            nn.ReLU(),
            nn.Linear(512, 64),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        self.logistic_regression = nn.Sequential(
            nn.Linear(2, out_dim),
            nn.Softmax(dim=1)
        )

    def forward(self, x):  # [10,40,80]
        conv1 = self.conv_3d1(x)
        pool1 = self.pool1(conv1)  # [10,20,40]
        conv2 = self.conv_3d2(pool1)
        pool2 = self.pool2(conv2)
        conv3 = self.conv_3d3(pool2)
        pool3 = self.pool3(conv3)  # [5,5,10]
        #pool3 = self.avgpool(pool3)
        x = pool3#.view(pool3.size(0), -1)
        out1 = self.fc1(x)  # [[-0.3055,-0.2215]]
        out2 = self.fc2(x)
        a = out1[:, 1]
        b = out2[:, 0]
        # print(a,b)
        ab = torch.stack((a, b), dim=1)
        # print('ab',ab)
        out = self.logistic_regression(ab)
        return out,out1,out2


#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

class PD_3dNet(nn.Module):
    def __init__(self,in_dim,out_dim):
        super(PD_3dNet,self).__init__()
        self.in_dim=in_dim
        self.out_dim=out_dim
        self.level1_Dim=64
        self.level2_Dim=96
        self.level3_Dim=128
        self.level4_Dim=196
        self.level5_Dim=256
        self.level6_Dim=512
        self.conv_3d1=conv_block_3dd(self.in_dim,4,3,2)
        self.conv_3d2=conv_block_3dd(4,16,3,2)
        self.pool1=maxpool_3d2()
        self.conv_3d3=conv_block_3dd(16,64,3,2)
        self.pool2=maxpool_3d2()
        self.conv_3d5=conv_block_3dd(64,128,2,1)
        self.pool3=maxpool_3d1()
        self.conv_3d9=conv_block_3dd(128,256,1,1)
        self.conv_3d12=conv_block_3dd(256,512,1,1)
        self.pool4=maxpool_3d1()
        self.fc=nn.Sequential(
            nn.Dropout(0.2),
            nn.Flatten(),
            nn.Linear(200704,512),#1124864,512#150528
            nn.Sigmoid(),
            nn.Linear(512,256),
            nn.Dropout(0.5 ),
            nn.Linear(256,128),
            nn.Linear(128,2))
        #self.out=nn.Softmax(dim=0)#[1,1]
        self.out=nn.Softmax(dim=1)

class PD_3d_seg_Net(nn.Module):
    def __init__(self,in_dim,out_dim):
        super(PD_3d_seg_Net,self).__init__()
        self.in_dim=in_dim
        self.out_dim=out_dim
        self.level1_Dim=64
        self.level2_Dim=96
        self.level3_Dim=128
        self.level4_Dim=196
        self.level5_Dim=256
        self.level6_Dim=512
        self.conv_3d1=conv_block_3dd(self.in_dim,4,3,1)
        self.conv_3d2=conv_block_3dd(4,16,3,1)
        self.pool1=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.conv_3d3=conv_block_3dd(16,64,3,1)
        self.pool2=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.conv_3d4=conv_block_3dd(64,128,3,1)
        self.conv_3d5=conv_block_3dd(128,256,3,1)
        self.pool3=nn.MaxPool3d(kernel_size=2,stride=2,padding=0)
        self.fc=nn.Sequential(
            nn.Dropout(0.2),
            nn.Flatten(),
            #nn.ReLU(),
            nn.Linear(64000,512),#1124864,512;106496,512
            nn.Sigmoid(),
            nn.ReLU(),
            nn.Linear(512,128),
            nn.Dropout(0.5 ),
            nn.ReLU(),
            nn.Linear(128,1)
        )
        #self.out=nn.Softmax(dim=0)#[1,1]
        #self.out=nn.Softmax(dim=1)

    def forward(self,x):
        conv1=self.conv_3d1(x)
        conv2=self.conv_3d2(conv1)
        pool1=self.pool1(conv2)
        conv3=self.conv_3d3(pool1)
        pool2=self.pool2(conv3)
        conv4=self.conv_3d4(pool2)
        conv5=self.conv_3d5(conv4)
        pool3=self.pool3(conv5)
        fc=self.fc(pool3)#[[-0.3055,-0.2215]]
        #out=self.out(fc)
        return fc

class BasicBlock(nn.Module):
    expansion=1

    def __init__(self,inplanes,planes,kernel_size=3,stride=1,downsample=None):
        super(BasicBlock,self).__init__()
        self.conv1=nn.Conv3d(inplanes,planes,kernel_size=kernel_size,stride=stride,padding=1,bias=False)
        self.bn1=nn.InstanceNorm3d(planes)
        self.relu=nn.LeakyReLU(inplace=True)
        self.conv2=nn.Conv3d(planes,planes,kernel_size=kernel_size,stride=stride,padding=1,bias=False)
        self.bn2=nn.InstanceNorm3d(planes)
        self.downsample=nn.Sequential(nn.Conv3d(inplanes,planes,kernel_size=1,stride=2),nn.InstanceNorm3d(planes))
        self.stride=stride

    def forward(self, x):
        residual=x
        out=self.conv1(x)
        out=self.bn1(out)
        out=self.relu(out)
        out=self.conv2(out)
        out=self.bn2(out)

        #if self.downsample is not None:
           # residual=self.downsample(x)

        out=F.relu(out)
        return out

class PD_3d_seg_resNet(nn.Module):
    def __init__(self,in_dim,out_dim):
        super(PD_3d_seg_resNet,self).__init__()
        self.in_dim=in_dim
        self.out_dim=out_dim
        self.level1_Dim=64
        self.level2_Dim=96
        self.level3_Dim=128
        self.level4_Dim=196
        self.level5_Dim=256
        self.level6_Dim=512
        self.conv_3d1=conv_block_3dd(self.in_dim,4,3,1)
        self.conv_3d2=conv_block_3dd(4,16,3,1)
        self.pool1=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.block1=BasicBlock(16,32)
        self.block2=BasicBlock(32,64)
        #self.conv_3d3=conv_block_3dd(16,64,3,1)
        self.pool2=nn.MaxPool3d(kernel_size=(1,2,2),stride=(1,2,2),padding=0)
        self.block3=BasicBlock(64,128)
        self.block4=BasicBlock(128,256)
        #self.conv_3d4=conv_block_3dd(64,128,3,1)
        #self.conv_3d5=conv_block_3dd(128,256,3,1)
        self.pool3=nn.MaxPool3d(kernel_size=2,stride=2,padding=0)
        self.fc=nn.Sequential(
            nn.Dropout(0.2),
            nn.Flatten(),
            #nn.ReLU(),
            nn.Linear(64000,512),#1124864,512;106496,512
            nn.Sigmoid(),
            nn.ReLU(),
            nn.Linear(512,128),
            nn.Dropout(0.5 ),
            nn.ReLU(),
            nn.Linear(128,1)#(128,2)->分类，(128,1)->回归
        )
        #self.out=nn.Softmax(dim=0)#[1,1]
        ##self.out=nn.Softmax(dim=1)

    def forward(self,x):
        conv1=self.conv_3d1(x)
        conv2=self.conv_3d2(conv1)
        pool1=self.pool1(conv2)
        block1=self.block1(pool1)
        block2=self.block2(block1)
        pool2=self.pool2(block2)
        block3=self.block3(pool2)
        block4=self.block4(block3)
        pool3=self.pool3(block4)
        fc=self.fc(pool3)#[[-0.3055,-0.2215]]
        #out=self.out(fc)
        return fc

#分类+回归

class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class Bottleneck3D(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(Bottleneck3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.conv3 = nn.Conv3d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class ResNet3D(nn.Module):

    def __init__(self, block, layers, num_classes=2):
        super(ResNet3D, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Sequential(nn.Linear(64, num_classes))#,nn.Softmax(dim=1))

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        x =self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x

class ResNet3D1(nn.Module):

    def __init__(self, block, layers, num_classes=2):
        super(ResNet3D1, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Sequential(nn.Linear(2048, num_classes))#,nn.Softmax(dim=1))

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        x = self.avgpool(x4)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class ResNet3D2(nn.Module):

    def __init__(self, block, layers, num_classes=2):
        super(ResNet3D2, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Sequential(nn.Linear(64, num_classes))#,nn.Softmax(dim=1))



    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def pd_all_net2(num_classes=2):
    #return ResNet3D2(Bottleneck3D, [3, 4, 6, 3], num_classes=2)
    #return PD_class_Net2(1,2)
    #return PD_reg_Net2(1,2)
    return PD_all_Net2(1,2)
    #return ResNet3D1(Bottleneck3D, [3, 4, 6, 3], num_classes=2)

def pd_resnet3d2(num_classes=2):
    return ResNet3D2(Bottleneck3D, [3, 4, 6, 3], num_classes=2)

def pd_class_net2(num_classes=2):
    return PD_class_Net2(1,2)

def pd_reg_net2(num_classes=2):
    return PD_reg_Net2(1,2)

def pd_resnet3d1(num_classes=2):
    return ResNet3D1(Bottleneck3D, [3, 4, 6, 3], num_classes=2)

    

