import torch
class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv = torch.nn.Sequential(
            #卷积层
            torch.nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2),
            #归一层
            torch.nn.BatchNorm2d(32),
            #激活层 Relu函数
            torch.nn.ReLU(),
            #最大池化
            torch.nn.MaxPool2d(2)
        )
        #fc层
        self.fc = torch.nn.Linear(14*14*32,10)

    def forward(self, x):
        out = self.conv(x)
        #图像数据展开
        out = out.view(out.size()[0], -1)
        out = self.fc(out)
        return out