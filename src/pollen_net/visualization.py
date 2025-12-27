import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.metrics import classification_report
import torch.nn.functional as F
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import torch 
import torchvision
import numpy as np
import os

def plot_metrics(history, save_path=None):
    """Plots training and validation metrics and optionally saves the graph."""
    plt.figure(figsize=(12, 5))
    
    # Loss
    plt.subplot(1, 2, 1)
    if 'train_loss' in history and history['train_loss']:
        plt.plot(history['train_loss'], label='Train Loss')
    if 'val_loss' in history and history['val_loss']:
        plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy
    plt.subplot(1, 2, 2)
    if 'train_acc' in history and history['train_acc']:
        plt.plot(history['train_acc'], label='Train Acc')
    if 'val_acc' in history and history['val_acc']:
        plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        file_path = os.path.join(save_path, 'training_metrics.png')
        plt.savefig(file_path)
        print(f"Metrics graph saved to {file_path}")
        
    plt.show()

def plot_confusion_matrix(model, loader, class_names, device, save_path=None):
    """Plots confusion matrix and optionally saves the graph."""
    model.eval()
    all_preds = []
    all_labels = []
    
    print("Generating Confusion Matrix...")
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        file_path = os.path.join(save_path, 'confusion_matrix.png')
        plt.savefig(file_path)
        print(f"Confusion matrix saved to {file_path}")
        
    plt.show()

def plot_roc_curves(model, loader, class_names, device, save_path=None):
    """Plots ROC curves and optionally saves the graph."""
    model.eval()
    y_test = []
    y_score = []
    
    print("Generating ROC Curves...")
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            y_test.extend(labels.cpu().numpy())
            y_score.extend(probs.cpu().numpy())
            
    y_test = np.array(y_test)
    y_score = np.array(y_score)
    n_classes = len(class_names)
    
    # Binarize labels for ROC calculation
    y_test_bin = label_binarize(y_test, classes=range(n_classes))
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    plt.figure(figsize=(10, 8))
    for i in range(n_classes):
        # Handle cases where a class might not be present in the validation set
        if np.sum(y_test_bin[:, i]) > 0:
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
            plt.plot(fpr[i], tpr[i], label=f'ROC curve {class_names[i]} (area = {roc_auc[i]:.2f})')
        else:
            print(f"Warning: Class {class_names[i]} not present in validation set, skipping ROC.")
        
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (Multiclass)')
    plt.legend(loc="lower right")
    
    if save_path:
        file_path = os.path.join(save_path, 'roc_curves.png')
        plt.savefig(file_path)
        print(f"ROC curves saved to {file_path}")
        
    plt.show()