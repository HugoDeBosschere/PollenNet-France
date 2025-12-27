import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time
import copy
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from sklearn.metrics import classification_report
import torch.nn.functional as F
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from tqdm import tqdm
import os
from .PollenNet import PollenNet
from .dataset import get_data_loaders
from .visualization import plot_confusion_matrix, plot_roc_curves, plot_metrics
import os 

# --- 1. CONFIGURATION ---
# Ajustez ces chemins vers vos dossiers une fois que vous aurez fusionné les Corylus
TRAIN_DIR = 'dataset/dataset_final_english/train'  
TEST_DIR = 'dataset/dataset_final_english/test'
BATCH_SIZE = 32
IMG_SIZE = 128  # Taille standard pour les CNN (ou 84x84 comme dans le papier original)
NUM_CLASSES = 13 # Exemple: Noisetier, Aulne, Graminées (si ajouté), Debris
NUM_EPOCH = 20

def set_seed(seed=7):
    """Sets the seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # If you use multi-GPU
    
    # Ensure deterministic behavior for CUDA (slightly slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seed set to: {seed}")

# --- 4. BOUCLE D'ENTRAINEMENT ---
def train_model(model, loaders, criterion, optimizer, num_epochs=25):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    model.to(device)
    since = time.time()
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    
    # HISTORIQUE : Dictionnaire pour enregistrer les métriques par epoch
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  
            else:
                model.eval()   

            running_loss = 0.0
            running_corrects = 0

            # Utilisez tqdm pour la barre de progression dans la console
            for inputs, labels in tqdm(loaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(loaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(loaders[phase].dataset)
            
            # Enregistrement dans l'historique
            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                # Sauvegarde du modèle AVEC la meilleure Accuracy de validation
                best_model_wts = copy.deepcopy(model.state_dict())
                print(">>> Nouveau meilleur modèle sauvegardé <<<")

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f}')

    # Charger le meilleur modèle (avec la meilleure Accuracy)
    model.load_state_dict(best_model_wts)
    return model, history # Renvoyer le modèle ET l'historique


if __name__ == '__main__':
    
    set_seed(7)
    # --- SETUP RESULTS FOLDER ---
    RESULTS_DIR = 'Results'
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
        print(f"Created Results directory at: {os.path.abspath(RESULTS_DIR)}")
    else:
        print(f"Saving to existing Results directory at: {os.path.abspath(RESULTS_DIR)}")

    # 1. Charger les DataLoaders
    loaders, detected_num_classes = get_data_loaders(
        train_dir=TRAIN_DIR,
        test_dir=TEST_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE
    )
    NUM_CLASSES_REAL = detected_num_classes
    print(f"Classes detected: {NUM_CLASSES_REAL}")
    
    class_names = loaders['train'].dataset.classes 
    
    # 2. Initialiser le modèle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Define paths inside the Results folder
    best_model_path = os.path.join(RESULTS_DIR, 'pollen_net_best_model.pth')
    history_path = os.path.join(RESULTS_DIR, 'training_history.pth')
    
    model = PollenNet(num_classes=NUM_CLASSES_REAL, img_size=IMG_SIZE)
    old_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    # Check if we can resume training
    if os.path.exists(best_model_path) and os.path.exists(history_path):
        weights = torch.load(best_model_path, map_location=device, weights_only=True)
        model.load_state_dict(weights)
        old_history = torch.load(history_path)
        print(f"Resuming from saved model: {best_model_path}")
    else:
        print("Starting training from scratch.") 

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 3. Lancer l'entraînement
    trained_model, training_history = train_model(model, loaders, criterion, optimizer, num_epochs=NUM_EPOCH)
    
    print("Training finished. Processing results...")
    
    # Merge histories
    if old_history['train_loss']:
        training_history['train_loss'] = old_history['train_loss'] + training_history['train_loss']
        training_history['train_acc'] = old_history['train_acc'] + training_history['train_acc']
        training_history['val_acc'] = old_history['val_acc'] + training_history['val_acc']
        training_history['val_loss'] = old_history['val_loss'] + training_history['val_loss']
    
    # 4. Afficher et Sauvegarder les Courbes de Performance
    plot_metrics(training_history, save_path=RESULTS_DIR)
    
    # 5. Afficher et Sauvegarder la Matrice de Confusion
    plot_confusion_matrix(trained_model, loaders['val'], class_names, device, save_path=RESULTS_DIR)
    
    # 6. Afficher et Sauvegarder les Courbes ROC
    plot_roc_curves(trained_model, loaders['val'], class_names, device, save_path=RESULTS_DIR)
    
    # 7. Sauvegarder le modèle et l'historique dans Results
    torch.save(trained_model.state_dict(), best_model_path)
    torch.save(training_history, history_path)
    print(f"\nModel and history saved successfully to '{RESULTS_DIR}'.")