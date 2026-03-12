import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

#深度可分离卷积
class DepthwiseSeparableConv1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise_conv = nn.Conv1d(  # 使用 Conv1d
            in_channels=in_ch,
            out_channels=in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_ch
        )
        self.pointwise_conv = nn.Conv1d(  # 使用 Conv1d
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=1,
            stride=1,
            padding=0
        )

    def forward(self, x):
        out = self.depthwise_conv(x)
        out = self.pointwise_conv(out)
        return out

#使用selayer的通道注意力机制
import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, channels, reduction_ratio=8):
        super(SEBlock, self).__init__()
        self.channels = channels
        self.reduction_ratio = reduction_ratio

        # Squeeze: 全局平均池化 (对时间维度进行池化)
        self.gap = nn.AdaptiveAvgPool1d(1)

        # Excitation: 两层全连接网络
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction_ratio, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 输入形状: (batch_size, channels, len)
        #x = x.transpose(1,2)#对len做通道注意力机制这是我自己加的
        batch_size, channels, _ = x.size()
        #print(x.shape)
        # Squeeze: 对时间维度进行全局平均池化
        squeezed = self.gap(x).view(batch_size, channels)  # 输出形状: (batch_size, channels)
        #print(x.shape)
        # Excitation: 通过全连接网络生成通道权重
        weights = self.fc(squeezed).view(batch_size, channels, 1)  # 输出形状: (batch_size, channels, 1)


        # 对输入进行加权
        x = x * weights  # 输出形状: (batch_size, channels, len)
        #x = x.transpose(1, 2)  # 对len做通道注意力机制这是我自己加的
        return x

#通道注意力机制
import numpy as np
import torch
from torch import nn


class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()

        #深度可分离卷积
        self.dscban1 = DepthwiseSeparableConv1D(in_ch=96,out_ch=48,kernel_size=3,stride=1,padding=1)
        self.channels = 512
        self.dscban2 = DepthwiseSeparableConv1D(in_ch=self.channels, out_ch=self.channels, kernel_size=3, stride=2, padding=1)
        self.dsc1 = DepthwiseSeparableConv1D(in_ch=self.channels,out_ch=self.channels,kernel_size=1,stride=1,padding=0)
        self.dsc3 = DepthwiseSeparableConv1D(in_ch=self.channels,out_ch=self.channels,kernel_size=3,stride=1,padding=1)
        self.dsc5 = DepthwiseSeparableConv1D(in_ch=self.channels,out_ch=self.channels,kernel_size=5,stride=1,padding=2)

        #正常卷积
        # self.dscban2 = nn.Conv1d(in_channels=512, out_channels=512, kernel_size=3, stride=2, padding=1)
        # self.dsc1 = nn.Conv1d(in_channels=512, out_channels=512, kernel_size=1, stride=1, padding=0)
        # self.dsc3 = nn.Conv1d(in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1)
        # self.dsc5 = nn.Conv1d(in_channels=512, out_channels=512, kernel_size=5, stride=1, padding=2)



        self.selayer_channelattention2 = SEBlock(self.channels)

        self.activation = nn.ELU()

        self.alpha = nn.Parameter(torch.ones(1))

        # self.linear1 = nn.Linear(self.channels, 256)#power128energy64
        # self.linear2 = nn.Linear(256, self.channels)
        # self.linear3 = nn.Linear(96,48)
        self.dropout = nn.Dropout(0.1)
    def forward(self, x):

        x = x.permute(0, 2, 1)

        x_1 = self.dsc1(x)
        x_1 = self.activation(x_1)
        x_3 = self.dsc3(x)
        x_3 = self.activation(x_3)
        x_5 = self.dsc5(x)
        x_5 = self.activation(x_5)

        x_m = x_1+x_3 + x_5 #+ x_7###
        x_m = self.selayer_channelattention2(x_m)

        x1 = self.dsc3(x_m)###
        x1 = self.activation(x1)
        x2 = x1+x_m#msff部分



        xban2 = self.dscban2(x2)
        xban2 = self.activation(xban2)#时间步滑动部分


        x2 = x2.transpose(1, 2)
        x = self.dscban1(x2)
        x = self.activation(x)

        # x = self.linear1(x2)
        # x = self.activation(x)
        # x = self.dropout(x)
        # x = self.linear2(x)
        #x = self.dscban1(x)
        x = x.transpose(1, 2)
        # x = self.linear3(x)
        # x = self.activation(x)#特征维度上滑动部分最后的#不加act表示的是这个



        x = x*self.alpha+(1-self.alpha)*xban2
        x = self.selayer_channelattention2(x)

        x = x.transpose(1, 2)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4*d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model,
                               out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(
            in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        # x = x + self.dropout(self.attention(
        #     x, x, x,
        #     attn_mask = attn_mask
        # ))
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x+y), attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(
            conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, attn_mask=attn_mask)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class EncoderStack(nn.Module):
    def __init__(self, encoders, inp_lens):
        super(EncoderStack, self).__init__()
        self.encoders = nn.ModuleList(encoders)
        self.inp_lens = inp_lens

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        x_stack = []
        attns = []
        for i_len, encoder in zip(self.inp_lens, self.encoders):
            inp_len = x.shape[1]//(2**i_len)
            x_s, attn = encoder(x[:, -inp_len:, :])
            x_stack.append(x_s)
            attns.append(attn)
        x_stack = torch.cat(x_stack, -2)

        return x_stack, attns
