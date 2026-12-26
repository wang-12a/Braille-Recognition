from paddle import nn
from models import ACTIVATIONS


def conv_bn(cin, cout, kernel, stride=1):
    return nn.Sequential(
        nn.Conv2D(cin, cout, kernel, stride=stride, padding=kernel // 2, bias_attr=False),
        nn.BatchNorm2D(cout),
    )


class Bottleneck(nn.Layer):
    def __init__(self, cin, width, stride, activation):
        super().__init__()
        cout = width * 4
        self.body = nn.Sequential(
            conv_bn(cin, width, 1), activation(),
            conv_bn(width, width, 3, stride), activation(),
            conv_bn(width, cout, 1),
        )
        self.shortcut = conv_bn(cin, cout, 1, stride) if cin != cout or stride != 1 else nn.Identity()
        self.activation = activation()

    def forward(self, x):
        return self.activation(self.body(x) + self.shortcut(x))


class ResNet50Light(nn.Layer):
    def __init__(self, conf):
        super().__init__()
        activation = ACTIVATIONS[conf['activation']]
        layers = [conv_bn(3, 32, 3), activation()]
        cin = 32
        for stage, count in enumerate((3, 4, 6, 3)):
            width = 32 * 2 ** stage
            for block in range(count):
                stride = 2 if stage and block == 0 else 1
                layers.append(Bottleneck(cin, width, stride, activation))
                cin = width * 4
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2D(1), nn.Flatten())
        self.dropout = nn.Dropout(conf['dropout'])
        self.fc = nn.Linear(cin, 26)

    def forward(self, x):
        return self.fc(self.dropout(self.features(x)))
