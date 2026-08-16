import torch
import torch.nn as nn
import math

# 构建Embedding层
class InputEmbedding(nn.Module):

    def __init__(self,d_model:int,vocab_size:int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.embedding(vocab_size,d_model)

    def forward(self,x):
        return self.embedding(x) * math.sqrt(self.d_model)


# 位置编码
class PositionEncoding(nn.Module):

    def __init__(self, d_model:int, seq_len:int,dropout:float) -> None:
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        #建立位置矩阵
        pe = torch.zeros(seq_len,d_model)

        #建立位置向量
        position = torch.arange(0,seq_len,dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))

        #偶数用sin
        pe[:,0::2] = torch.sin(position*div_term)
        #奇数用cos
        pe[:,1::2] = torch.cos(position*div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer('pe',pe)

    def forward(self,x):
        x = x + (self.pe[:,:x.shape[1],:]).requires_grad_(False)
        return self.dropout(x)


# layer normalization
class LayerNomalization(nn.module):

    def __int__(self,eps:float = 10**-6) -> None:
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))#用于相乘
        self.bias = nn.Parameter(torch.ones(1))#用于相加

    def forward(self,x):
        mean = x.mean(dim = -1,keepdim=True)
        std = x.std(dim=-1,keepdim=True)
        return self.alpha * (x-mean)/(std + self.eps) + self.bias

# 前馈层
class FeedForwardBlock(nn.Module)

    def __init__(self, d_model:int,d_ff:int,dropout:float)->None:
        super().__init__()
        self.linear_1 = nn.Linear(d_model,d_ff)
        self.dropout =nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff,d_model)

    def forward(self,x):
        # (Batch,seq_len,d_model) --> (Batch,Seq_len,d_ff) --> (Batch,Seq_len,d_model)
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))