from torch import nn 


class PollenNet(nn.Module):
    def __init__(self, num_classes, img_size):
        super(PollenNet, self).__init__()
        
        # Partie Convolutionnelle (Feature Extraction)
        self.features = nn.Sequential(
            # Conv 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Conv 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Conv 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.MaxPool2d(2, 2),
            
            
            # Conv 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.5),

            
        )
        
        # Partie Classification (Fully Connected)
        # Calcul de la taille aplatie : 128 / 2^4 (4 poolings) = 8. Donc 8*8*256
        self.flatten_dim = 256 * (img_size // 16) * (img_size // 16)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5), # Dropout pour éviter le surapprentissage

            nn.Linear(512, num_classes),
                    )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x