"""
@function:  基于LeNet识别MNIST数据集手写数字
@Author:    zsf
"""

import torch
import torchvision.datasets as dataset
import torchvision.transforms as transforms
import torch.utils.data as data_utils
from torch import nn
from CNN import CNN

###########数据加载###########
train_data = dataset.MNIST(
    root="mnist",
    train=True,
    transform=transforms.ToTensor(),
    download=True
)

test_data = dataset.MNIST(
    root="mnist",
    train=False,
    transform=transforms.ToTensor(),
    download=True
)


##########加载数据###########
train_loader = torch.utils.data.DataLoader(
    dataset=train_data,
    batch_size=64,
    shuffle=True
)
test_loader = torch.utils.data.DataLoader(
    dataset=test_data,
    batch_size=64,
    shuffle=True
)
cnn = CNN()
cnn = cnn.cuda()

##########损失函数##########
loss_func = nn.CrossEntropyLoss()

##########优化函数##########
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.01)

##########训练过程##########
#epoch = 一次训练数据全部训练一次
for epoch in range(10):
    for index, (images,labels) in enumerate(train_loader):
        images = images.cuda()
        labels = labels.cuda()
        #前向传播
        outputs = cnn(images)
        #传入输出层节点和真实标签计算损失函数
        loss = loss_func(outputs, labels)
        #清空梯度
        optimizer.zero_grad()
        #反向传播
        loss.backward()
        optimizer.step()

    ##########测试集验证##########
    loss_test = 0
    rightValue = 0
    for index2, (images,labels) in enumerate(test_loader):
        images = images.cuda()
        labels = labels.cuda()
        outputs = cnn(images)

        loss_test += loss_func(outputs, labels)
        _, pred = outputs.max(1)
        rightValue += pred.eq(labels).sum()
        print("epoch={},当前批次{}/{},loss为{},准确率:{}".format(epoch + 1, index2 + 1, len(test_data), loss_test, rightValue/len(test_data)))

torch.save(cnn, "mnist_model.pkl")

