import numpy as np
from PIL import Image
import paddle
from paddle import nn
def pixels(im):
    return np.asarray(im.convert('RGB').resize((28,28)), dtype='float32').transpose(2,0,1)/255.

def alexnet(cfg, version=2):
    layers = []
    activation = {'relu': nn.ReLU, 'leakyrelu': nn.LeakyReLU}[cfg['activation'].lower().replace('_', '')]
    c = 3
    for i,k in enumerate([32, 64, 128, 128, 128 if version == 2 else 64]):
        layers.extend([nn.Conv2D(c,k,3,padding=1), nn.BatchNorm2D(k), activation()])
        if i in (0, 1) or (i == 4 and version == 1):
            layers.append(nn.MaxPool2D(2,2))
        c = k
    if version == 2:
        layers.append(nn.AdaptiveAvgPool2D((3, 3)))
    return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(cfg['dropout']),
                         nn.Linear(c * 3 * 3,256), activation(), nn.Dropout(cfg['dropout']),
                         nn.Linear(256,128), activation(), nn.Linear(128,26))


def transform(info):
    def apply(image):
        return paddle.to_tensor((pixels(image)-info['mean'])/info['std'])
    return apply
