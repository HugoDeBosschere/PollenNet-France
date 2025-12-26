import os
import shutil
import pandas as pd
import random 
import PIL
from PIL import Image
from tqdm import tqdm

# --- 1. CONFIGURATION ---
# Paths
PATH_POLLEN13K_TRAIN = "dataset/Pollen13K/train/images" 
PATH_POLLEN13K_TEST_IMGS = "dataset/Pollen13K/test" 
# CRITICAL: Path to the CSV defining classes for the Pollen13K test folder
PATH_POLLEN13K_TEST_JSON = "dataset/Pollen13K/test_labels.json" 

PATH_POLLEN20L_IMGS = "dataset/pollen20l_images"
PATH_POLLEN20L_CSV = "dataset/pollen20l_images/bboxes.csv"
PATH_POLLEN23E_ROOT = "dataset/Pollen23E"

DEST_DIR = "dataset/dataset_final_english" 

TRAIN_PROPORTION = 0.85 

# --- 2. MAPPINGS ---
MAP_13K = {
    '1': 'hazel', '2': 'hazel', '3': 'alder', '4': 'alder' 
}

# Used for Pollen13K Test CSV mapping
MAP_13K_NAMES = {
    'Corylus': 'hazel', 'Alnus': 'alder' 
}

MAP_20L = {
    'hazel': 'hazel', 'alder': 'alder', 'birch': 'birch',
    'willow': 'willow', 'maple': 'maple', 'grass': 'grass',
    'mugwort': 'mugwort', 'nettle': 'nettle', 'plantain': 'plantain',
    'sorrel': 'sorrel', 'pigweed': 'pigweed'
}

# --- 3. HELPER FUNCTIONS ---

def create_folders(dict_class):
    """Creates the folder structure."""
    splits = ['train', 'test']
    all_classes = set(MAP_13K.values()) | set(MAP_20L.values()) | {'grass', 'eucalyptus','palms'}
    
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)
    for class_name in all_classes:
        dict_class[class_name] = 0
        for split in splits:
            path = os.path.join(DEST_DIR, split, class_name)
            os.makedirs(path, exist_ok=True)

def get_random_split_path(class_name):
    """
    Used ONLY for P20L and P23E to split them randomly.
    Returns the full destination folder path.
    """
    split_name = 'train' if random.random() < TRAIN_PROPORTION else 'test'
    return os.path.join(DEST_DIR, split_name, class_name)

# --- 4. POLLEN 13K PROCESSING ---

def process_pollen13k_train(dict_class):
    """
    dict_class is a dictionnary where the keys are the classes and the values the number of images of this class in the train dataset
    Moves P13K Train images STRICTLY to the 'train' destination.
    No random splitting here.
    Counter and counter class are ints to know how many images are used to train the classifier
    """
    print("\n--- Processing Pollen13K (Train Source) ---")
    for src_folder, dest_class in MAP_13K.items():
        counter_class = 0
        src_path = os.path.join(PATH_POLLEN13K_TRAIN, src_folder) 
        
        if not os.path.exists(src_path):
            continue
            
        files = os.listdir(src_path)
        # Direct path to TRAIN
        dest_folder = os.path.join(DEST_DIR, 'train', dest_class)
        
        for f in tqdm(files, desc=f"P13K Train {src_folder}"):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                new_name = f"p13k_train_{src_folder}_{f}"
                shutil.copy2(os.path.join(src_path, f), os.path.join(dest_folder, new_name))
                counter_class += 1 
        dict_class[dest_class] += counter_class


def process_pollen13k_test_set():
    """
    Moves P13K Test images STRICTLY to the 'test' destination 
    based on the ground truth CSV.
    """
    print("\n--- Processing Pollen13K (Test Source) ---")
    
    if not os.path.exists(PATH_POLLEN13K_TEST_JSON):
        print(f"ERROR: Pollen13K Test CSV not found at {PATH_POLLEN13K_TEST_JSON}")
        return

    try:
        # Adjust reading depending on your CSV format (headers, separators)
        df = pd.read_json(PATH_POLLEN13K_TEST_JSON)
        if 'filename' not in df.columns:
            df.columns = ['filename', 'class'] 
    except Exception as e:
        print(f"Error reading P13K Test CSV: {e}")
        return

    for _, row in tqdm(df.iterrows(), total=len(df), desc="P13K Test"):
        filename = row['filename']
        raw_class = str(row['class']) 
        
        # Map class names
        if raw_class in MAP_13K: 
            dest_class = MAP_13K[raw_class]
        elif raw_class in MAP_13K_NAMES:
            dest_class = MAP_13K_NAMES[raw_class]
        else:
            continue 

        src_file = os.path.join(PATH_POLLEN13K_TEST_IMGS, filename)
        if os.path.exists(src_file):
            # Direct path to TEST
            dest_folder = os.path.join(DEST_DIR, 'test', dest_class)
            
            new_name = f"p13k_test_{filename}"
            shutil.copy2(src_file, os.path.join(dest_folder, new_name))

# --- 5. POLLEN 23E PROCESSING ---

def process_pollen23e(dict_class):
    """
    Processes P23E. Since this dataset has no dedicated test set,
    we still use random splitting here to ensure the model sees these classes in validation.
    """
    print("\n--- Processing Pollen23E ---")
    
    if not os.path.exists(PATH_POLLEN23E_ROOT):
        return

    files = os.listdir(PATH_POLLEN23E_ROOT)
    counter_grass = 0 
    counter_eucalyptus = 0 
    counter_palms = 0
    for f in tqdm(files, desc="P23E"):
        f_lower = f.lower()
        original_image_path = os.path.join(PATH_POLLEN23E_ROOT,f_lower)
        if f_lower.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
            try:
                with Image.open(original_image_path) as img:

                    dest_class = None
                    if f_lower.startswith('urochloa'):
                        dest_class = 'grass'
                        counter_grass +=1
                    elif f_lower.startswith('eucalipto'):
                        dest_class = 'eucalyptus'
                        counter_eucalyptus +=1
                    elif f_lower.startswith('aecaceae') or f_lower.startswith('syagrus'):
                        dest_class = 'palms'
                        counter_palms +=1
                    else:
                        continue
                    
                    # Still using random split here to ensure valid evaluation on this source
                    dest_folder = get_random_split_path(dest_class)
                    new_name = f"p23e_{f}"
                    if not new_name.lower().endswith(('.jpg', '.png')):
                        new_name += ".jpg"

                    save_path = os.path.join(dest_folder, new_name)
                    img.save(save_path)
            except Exception as e:
                print(f"Probleme : {e}")

    dict_class['grass'] += counter_grass
    dict_class['eucalyptus'] += counter_eucalyptus
    dict_class['palms'] += counter_palms
# --- 6. POLLEN 20L PROCESSING ---

def process_pollen20l(dict_class):
    """Découpage des fichiers de POLLEN20L-det et application de la répartition."""
    print("\n--- Traitement de POLLEN20L-det (Découpage & Séparation Train/Test) ---")
    
    try:
        df = pd.read_csv(PATH_POLLEN20L_CSV)
        # Assurez-vous que les colonnes sont bien nommées comme attendu
        df.columns = ["filename","xmin","ymin","xmax","ymax","class"] 
    except Exception as e:
        print(f"Erreur fatale : Impossible de lire le CSV à {PATH_POLLEN20L_CSV}")
        print(e)
        return

    df_filtered = df[df['class'].isin(MAP_20L.keys())]
    print(f"Découpage de {len(df_filtered)} annotations pour les classes cibles...")
    
    for index, row in tqdm(df_filtered.iterrows(), total=df_filtered.shape[0]):
        filename = row['filename']
        class_name = row['class']
        
        coords = (row['xmin'], row['ymin'], row['xmax'], row['ymax'])
        original_image_path = os.path.join(PATH_POLLEN20L_IMGS, filename)
        
        if not os.path.exists(original_image_path):
            print("Pollen 20l the original_image_path is not found")
            continue
        try:
            with Image.open(original_image_path) as img:
                # 1. Déterminer la destination (Train ou Test)
                dest_folder = get_random_split_path(class_name)
                
                # 2. Découpage (CROP)
                cropped_img = img.crop(coords)
                
                # 3. Sauvegarde
                new_filename = f"p20l_{os.path.splitext(filename)[0]}_{index}.jpg"
                save_path = os.path.join(dest_folder, new_filename)
                
                cropped_img.save(save_path)
                dict_class[class_name] += 1

        except Exception as e:
            # Souvent causé par des coordonnées de crop invalides ou des fichiers corrompus
            print(f"Erreur lors du découpage/sauvegarde de {filename}: {e}") 
            pass
# --- 7. MAIN EXECUTION ---

if __name__ == "__main__":
    dict_class = {}
    print(f"Starting Dataset Merge -> {DEST_DIR}")
    random.seed(7) # Seed changed to 7
    
    create_folders(dict_class)

    # 1. P13K Train -> Goes to Train folder
    process_pollen13k_train(dict_class)
    
    # 2. P13K Test -> Goes to Test folder
    process_pollen13k_test_set()
    
    
    
    # 4. P20L -> Random Split (85/15)
    process_pollen20l(dict_class)

    # 3. P23E -> Random Split (85/15)
    process_pollen23e(dict_class)
    print(f"le dictionnaire avec toutes les classes : {dict_class}")
    print(f"nombre total d'images utilisées pour le train : {sum(dict_class.values())}")
    print("\n✅ Dataset generation complete.")
    print(f"Train data: {os.path.join(DEST_DIR, 'train')}")
    print(f"Test data:  {os.path.join(DEST_DIR, 'test')}")