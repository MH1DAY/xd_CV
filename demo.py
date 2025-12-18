import cv2
import torch
import torchvision.datasets as dataset
import torchvision.transforms as transforms
import torch.utils.data as data_utils
from torch import nn
from CNN import CNN


test_data = dataset.MNIST(
    root="mnist",
    train=False,
    transform=transforms.ToTensor(),
    download=True
)

test_loader = torch.utils.data.DataLoader(
    dataset=test_data,
    batch_size=64,
    shuffle=True
)

cnn = torch.load("mnist_model.pkl")
cnn = cnn.cuda()
loss_test = 0
rightValue = 0
loss_func = nn.CrossEntropyLoss()
for index, (images, labels) in enumerate(test_loader):
    images = images.cuda()
    labels = labels.cuda()
    outputs = cnn(images)

    loss_test += loss_func(outputs, labels)
    _, pred = outputs.max(1)
    rightValue += pred.eq(labels).sum()

    images = images.cpu().numpy()
    labels = labels.cpu().numpy()
    pred = pred.cpu().numpy()

    for idx in range(images.shape[0]):
        im_data = images[idx]
        im_data = im_data.transpose((1, 2, 0))
        im_label = labels[idx]
        im_pred = pred[idx]
        print("预测值：{}".format(im_pred))
        print("真实值：{}".format(im_label))
        cv2.imshow("test", im_data)
        cv2.waitKey(0)

print("loss为{},准确率:{}".format( loss_test,rightValue/len(test_data)))
