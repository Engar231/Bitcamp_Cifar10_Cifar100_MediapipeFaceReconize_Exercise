# cifar100_resnet50_training_and_gui.py
# Requisiti: tensorflow, pillow, numpy, matplotlib (opzionale), tkinter (builtin)
# Esempio: pip install tensorflow pillow numpy matplotlib

import os #gestione file e percorsi.
import numpy as np #array numerici, manipolazione dati.
import tensorflow as tf
from tensorflow.keras import layers, models #per costruire, addestrare e salvare il modello.
from tensorflow.keras.applications import ResNet50 #modello pre-addestrato (ImageNet) che useremo per transfer learning.
from tensorflow.keras.preprocessing import image #funzioni per caricare immagini da file.
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping 
#strumenti per salvare il modello migliore (ModelCheckpoint), ridurre LR se il training rallenta (ReduceLROnPlateau) o fermare early (EarlyStopping).
from tensorflow.keras import mixed_precision #mixed_precision → opzionale per velocizzare training su GPU compatibili.
from tensorflow.keras.datasets import cifar100 #cifar100 → dataset con 100 classi.
import tkinter as tk
from tkinter import filedialog, messagebox #per GUI, filedialog per aprire file, messagebox per errori.
from PIL import Image, ImageTk #→ per visualizzare le immagini nella GUI.


# ------------------------------------------------------------
# CONFIGURAZIONI E COSTANTI
# ------------------------------------------------------------
MODEL_SAVE_PATH = "resnet50_cifar100.keras" #Dove salvare il modello e in che formato.
BATCH_SIZE = 64        # grandezza del batch
EPOCHS = 15            # puoi aumentare se hai tempo/GPU
FINE_TUNE = True       # metti True per provare fine-tuning dopo il training base
FINE_TUNE_UNITS = 50   # numero di layer finali da sbloccare per fine-tune
IMG_SIZE = 32          # CIFAR sono 32x32 quindi è inutile mettere oltre quel pixxellaggio
NUM_CLASSES = 100      #Il limite del Cifar è 100, quindi inutile andare oltre

# Abilita mixed precision se hai GPU con supporto (opzionale)
# mixed_precision.set_global_policy('mixed_float16')
'''
# ------------------------------------------------------------
# 1) CARICAMENTO CIFAR-100
# ------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = cifar100.load_data(label_mode='fine')
print("x_train shape:", x_train.shape, "y_train shape:", y_train.shape)
#X-train in questo caso conviene le immagini di training (50000, 32, 32, 3)
#y-train contiene le etichette corrispondenti (50000, 1)

# ------------------------------------------------------------
# 2) PREPROCESSING (In questo caso Normalizzazione dei Pixel da 0-255 a 0-1) - Necessario perché CNN funziona meglio con valori piccoli
# ------------------------------------------------------------
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

# y sono shape (n,1), ma Keras accetta così con sparse_categorical_crossentropy

# ------------------------------------------------------------
# 3) DATA AUGMENTATION (layer Keras) - Aumenta i dati artificialmente.
# ------------------------------------------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"), #Capovolge le immagini
    layers.RandomRotation(0.08), #Ruota leggermente
    layers.RandomZoom(0.08), #Zoom in/out
], name="data_augmentation") #Tutto fatto al volo durante il training, non modifica le immagini originali.

# ------------------------------------------------------------
# 4) COSTRUZIONE MODELLO (Transfer Learning con ResNet50)
# ------------------------------------------------------------
def build_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    #1 - Base ResNet50
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape) #Carica il resnet50 senza l'ultimo layer (includetop=false)
    base_model.trainable = False  # congela la base , non aggiorniamo i pesi della base inizialmente.
    #2 - Input e Augmentation
    inputs = layers.Input(shape=input_shape) #Qui mettiamo il limite, che è definito sopra dal global e della definizione
    x = data_augmentation(inputs)                 # augmentation per rendere più robusto il modello
    #3 - Preprocess Input
    x = tf.keras.applications.resnet.preprocess_input(x * 255.0) 
    # ResNet si aspetta valori pre-processari come in Imagenet, per questo si moltiplica per 255 e usiamo preprocess input
    #4 - Base Model
    x = base_model(x, training=False) #Estrae feature dalle immagini, batchnorm e dropout della base restano fissi
    #5 - Classificatore
    x = layers.GlobalAveragePooling2D()(x) #riduce dimensioni feature map a vettore
    x = layers.Dense(256, activation='relu')(x) #classificatore intermedio
    x = layers.Dropout(0.4)(x) #classificatore intermedio
    outputs = layers.Dense(num_classes, activation='softmax')(x) #output finale 100 classi

    model = models.Model(inputs, outputs)
    return model, base_model

model, base_model = build_model()
model.summary()

# ------------------------------------------------------------
# 5) COMPILAZIONE E CALLBACKS
# ------------------------------------------------------------
opt = tf.keras.optimizers.Adam(learning_rate=1e-4) #Adam con LR basso per stabilità
model.compile(optimizer=opt,
              loss='sparse_categorical_crossentropy', #Sparse categorical perché le etichette sono interi (0-99)
              metrics=['accuracy'])

# ------------------------------------------------------------
# 5.2) COMPILAZIONE E CALLBACKS
# ------------------------------------------------------------
callbacks = [
    ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_accuracy', mode='max'),#Salva il miglior modello
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1), #Riduce il learning rate se il modello non migliora
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1) #ferma il training se non migliora da un po'
]

# ------------------------------------------------------------
# 6) TRAINING
# ------------------------------------------------------------
# Nota: se hai poca RAM/GPU, considera usare tf.data.Dataset per efficienza.
history = model.fit( #Addestriamo il modello su cifar-100
    x_train, y_train,
    validation_data=(x_test, y_test), #Veritifca accuratezza sul test set durante il training
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
) 

# ------------------------------------------------------------
# 7) VALUTAZIONE E SALVATAGGIO (già handled da ModelCheckpoint)
# ------------------------------------------------------------
loss, acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {acc * 100:.2f}%")
# model.save(MODEL_SAVE_PATH)  # già salvato dal checkpoint

# ------------------------------------------------------------
# 8) FINE-TUNING (opzionale, se FINE_TUNE True)
# ------------------------------------------------------------
if FINE_TUNE:
    # sblocca gli ultimi layer deella base Resnet50 per migliorare performance
    base_model.trainable = True
    # imposta solo gli ultimi N layer sbloccati (le prime parti resteano congelate)
    for layer in base_model.layers[:-FINE_TUNE_UNITS]: 
        layer.trainable = False
    for layer in base_model.layers[-FINE_TUNE_UNITS:]: #Riaddestra se soono pochi
        layer.trainable = True

    # compila con learning rate più basso
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # ri-addestra per poche epoche (attenzione al sovraddestramento)
    ft_epochs = 5
    print("Starting fine-tuning...")
    history_ft = model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=ft_epochs,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    loss, acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"Post fine-tune test accuracy: {acc * 100:.2f}%")
    model.save(MODEL_SAVE_PATH)  # salva il modello fine-tunato
'''
# ------------------------------------------------------------
# 9) GUI Tkinter per predire immagini esterne
# ------------------------------------------------------------
# Labels umani: sostituisci con i nomi reali se li hai; altrimenti fallback "Classe i"
# Se vuoi i nomi CIFAR-100 "fine labels" puoi copiarli da una fonte e incollarli qui.
labels = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed',
    'bee', 'beetle', 'bicycle', 'bottle', 'bowl', 'boy',
    'bridge', 'bus', 'butterfly', 'camel', 'can', 'castle',
    'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup',
    'dinosaur', 'dolphin', 'elephant', 'flatfish', 'forest',
    'fox', 'girl', 'hamster', 'house', 'kangaroo', 'keyboard',
    'lamp', 'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster',
    'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter',
    'palm_tree', 'pear', 'pickup_truck', 'pine_tree', 'plain',
    'plate', 'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon',
    'ray', 'road', 'rocket', 'rose', 'sea', 'seal', 'shark',
    'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider',
    'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
    'tank', 'telephone', 'television', 'tiger', 'tractor',
    'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale',
    'willow_tree', 'wolf', 'woman', 'worm'
]

# Carica il modello salvato (assicurati che MODEL_SAVE_PATH esista)
try:
    gui_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
except Exception as e:
    print("ATTENZIONE: impossibile caricare il modello salvato:", e)
    gui_model = model  # fallback se siamo nella stessa sessione

# GUI
root = tk.Tk()
root.title("CIFAR-100 - Predizione (ResNet50 Transfer Learning)")
root.geometry("640x480")
root.configure(bg="black")

font_title = ("Segoe UI", 14, "bold")
font_btn = ("Segoe UI", 12, "bold")

title = tk.Label(root, text="CIFAR-100 - Predizione", bg="black", fg="white", font=font_title)
title.pack(pady=8)

# Frame per immagini
frame_imgs = tk.Frame(root, bg="black")
frame_imgs.pack(pady=10)

orig_label = tk.Label(frame_imgs, bg="black")
orig_label.grid(row=0, column=0, padx=10)

proc_label = tk.Label(frame_imgs, bg="black")
proc_label.grid(row=0, column=1, padx=10)

result_label = tk.Label(root, text="", bg="black", fg="cyan", font=("Segoe UI", 12, "bold"))
result_label.pack(pady=10)

def carica_e_predici(): #caricamento tramite filedialog
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if not file_path:
        return

    try:
        # originale per display
        img_orig = Image.open(file_path).convert("RGB")
        disp = ImageTk.PhotoImage(img_orig.resize((200,200)))
        orig_label.configure(image=disp)
        orig_label.image = disp

        # preprocess per modello (32x32)
        img_small = img_orig.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img_small).astype("float32") / 255.0
        arr = arr.reshape(1, IMG_SIZE, IMG_SIZE, 3)

        # mostra come "vede" il modello (upscale nearest per evidenziare pixel)
        disp_proc = ImageTk.PhotoImage(img_small.resize((200,200), Image.NEAREST))
        proc_label.configure(image=disp_proc)
        proc_label.image = disp_proc

        # predizione
        preds = gui_model.predict(arr)
        idx = int(np.argmax(preds, axis=1)[0])
        conf = float(np.max(preds)) * 100.0
        cls_name = labels[idx] if idx < len(labels) else f"Classe {idx}"
        result_label.configure(text=f"Classe predetta: {cls_name} ({conf:.1f}%)")
    except Exception as e:
        messagebox.showerror("Errore", f"Problema durante la predizione:\n{e}")

btn = tk.Button(root, text="📂 Carica immagine", command=carica_e_predici, font=font_btn, bg="black", fg="white")
btn.pack(pady=12)

root.mainloop()
