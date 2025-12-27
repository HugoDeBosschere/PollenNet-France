# dataset.py
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_data_loaders(train_dir, test_dir, img_size, batch_size):
    # Use the arguments passed to the function
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)), # uses argument
        transforms.RandomRotation(180),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)), # uses argument
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset_train = datasets.ImageFolder(train_dir, transform=train_transforms)
    dataset_val = datasets.ImageFolder(test_dir, transform=val_transforms)

    loaders = {
        'train': DataLoader(dataset_train, batch_size=batch_size, shuffle=True),
        'val': DataLoader(dataset_val, batch_size=batch_size, shuffle=False)
     }
    return loaders, len(dataset_train.classes)