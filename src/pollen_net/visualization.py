def plot_metrics(history):
    """
    Trace les courbes d'Accuracy et de Loss avec style académique.
    L'axe des époques commence à 1 et utilise des marqueurs discrets.
    """
    
    # Création de l'axe des époques commençant à 1
    epochs = range(1, len(history['train_acc']) + 1)
    
    # Configuration du style pour le poster
    plt.style.use('seaborn-v0_8-whitegrid') # Style propre et clair
    plt.rcParams.update({'font.size': 12}) # Augmenter la taille de la police
    fig, ax1 = plt.subplots()
    # --- Courbe d'Accuracy ---
    # Utilisation de marqueurs (o) et de lignes pointillées (--)
    ax1.plot(epochs, history['train_acc'], marker='o', linestyle='--', label='Train Accuracy')
    ax1.plot(epochs, history['val_acc'], marker='s', linestyle='-', label='Validation Accuracy') # 's' = carré
    
    ax1.set_title('Accuracy by Epoch', fontsize=14)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_xticks(epochs) # Forcer les étiquettes pour chaque époque
    ax1.legend(loc='lower right')
    

def plot_confusion_matrix(model, dataloader, class_names, device, cmap = 'Blues'):
    """Génère et affiche la Matrice de Confusion avec style académique."""
    
    model.eval()
    y_true = []
    y_pred = []
    
    # Collecte des prédictions
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # Création de la Matrice de Confusion
    cm = confusion_matrix(y_true, y_pred)
    
    # Configuration du style pour le poster
    plt.rcParams.update({'font.size': 10}) 
    plt.figure(figsize=(14, 12)) # Très grande taille pour la lisibilité
    
    # Utilisation de Seaborn pour une heatmap claire
    sns.heatmap(cm, 
                annot=True,              # Afficher les nombres
                fmt='d',                 # Format entier
                cmap='Blues',            # Utiliser une colormap vive et moderne (ou 'Blues' si vous préférez le bleu)
                linewidths=0.5,          # Lignes pour séparer les cellules
                linecolor='white',
                xticklabels=class_names, 
                yticklabels=class_names)
                
    plt.title('Confusion matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    
    # S'assurer que les étiquettes X ne se chevauchent pas
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.show()
    
    # Affichage du Rapport de Classification (Précision, Rappel, F1-Score)
    print("\n--- Rapport de Classification (Jeu de Validation) ---")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

def plot_roc_curves(model, dataloader, class_names, device):
    """
    Calcule et trace les courbes ROC pour le problème multi-classe (OvR).
    """
    
    model.eval()
    y_true = []
    y_scores = [] # Les probabilités de sortie du modèle
    
    # 1. Collecte des données
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            # Obtention des probabilités (après softmax)
            outputs = model(inputs)
            probabilities = F.softmax(outputs, dim=1) 
            
            y_true.extend(labels.cpu().numpy())
            y_scores.extend(probabilities.cpu().numpy())

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    
    # 2. Conversion des labels réels en format binarisé (One-Hot Encoding)
    # Nécessaire pour l'approche One-vs-Rest
    n_classes = len(class_names)
    y_true_binarized = label_binarize(y_true, classes=range(n_classes))

    # 3. Calcul des métriques ROC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        # Calcule le FPR et le TPR pour chaque classe
        fpr[i], tpr[i], _ = roc_curve(y_true_binarized[:, i], y_scores[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    # 4. Micro-moyenne (Agrégation de toutes les prédictions)
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_binarized.ravel(), y_scores.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    # 5. Affichage des courbes
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(12, 10))

    # Tracé de la micro-moyenne (en gras)
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-Avg ROC (AUC = {roc_auc["micro"]:.4f})',
             color='deeppink', linestyle=':', linewidth=4)

    # Tracé des courbes individuelles
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], 
                 label=f'ROC {class_names[i]} (AUC = {roc_auc[i]:.3f})', 
                 linestyle='--', alpha=0.7)

    # Tracé de la ligne de chance (AUC = 0.5)
    plt.plot([0, 1], [0, 1], 'k--', label='Chance (AUC = 0.5)')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=14)
    plt.ylabel('True Positie Rate (TPR)', fontsize=14)
    plt.title('ROC Curves, One versus all', fontsize=16)
    plt.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.show()