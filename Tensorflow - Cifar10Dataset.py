'''
Esercizio: Classificazione di Immagini con una CNN su CIFAR-10 + GUI 
Obiettivo 
Realizzare un programma in Python che addestra una rete neurale convoluzionale (CNN) 
sul dataset CIFAR-10 per classificare immagini in 10 categorie (aereo, automobile, uccello, 
gatto, cervo, cane, rana, cavallo, nave, camion). 
Al termine dell’addestramento, il modello dovrà essere salvato su file e sarà possibile 
utilizzare una GUI (Tkinter) per caricare una nuova immagine da disco e farla classificare dal 
modello. 
 
Parte 1 – Addestramento del modello CNN 
1. Importare le librerie necessarie (tensorflow, keras, numpy, matplotlib). 
2. Caricare il dataset CIFAR-10 già fornito da Keras. 
o Ricordare che le immagini hanno dimensione 32x32 con 3 canali (RGB). 
o x_train: 50.000 immagini, y_train: etichette associate. 
o x_test: 10.000 immagini di test. 
3. Normalizzare i dati (portare i valori dei pixel da [0,255] a [0,1]). 
4. Costruire una CNN con più strati convoluzionali, max-pooling e dropout. 
o Suggerimento: ispirarsi all’architettura Conv2D → Conv2D → MaxPooling → 
Dropout → Conv2D → Conv2D → MaxPooling → Dropout → Flatten → Dense → 
Dropout → Dense finale. 
5. Compilare il modello con: 
o Ottimizzatore: adam 
o Funzione di perdita: sparse_categorical_crossentropy 
o Metriche: accuracy 
6. Addestrare il modello con: 
o batch_size = 64 
o epochs = 15 (potete provare a salire per migliorare i risultati) 
o validation_data=(x_test, y_test) 
7. Valutare il modello sul test set e stampare l’accuratezza finale. 
8. Salvare il modello in un file cifar10_cnn.h5. 
 
Parte 2 – Creazione di una GUI con Tkinter 
1. Creare una finestra GUI con Tkinter. 
2. Aggiungere un pulsante per caricare un’immagine (formato .jpg o .png). 
3. Quando viene caricata: 
o Ridimensionarla a 32x32 pixel. 
o Convertirla in array NumPy e normalizzare i valori dei pixel. 
o Aggiungere una dimensione per il batch → reshape(1, 32, 32, 3). 
4. Passarla al modello addestrato (model.predict()). 
5. Mostrare in un label della GUI la classe prevista (es. "Classe predetta: gatto"). 
6. (Facoltativo) Mostrare anche l’immagine caricata accanto al risultato. 

Parte 3 – Guida all’uso del modello 
1. Eseguire il training solo la prima volta. 
o Il file cifar10_cnn.h5 verrà salvato sul disco. 
2. Le volte successive sarà possibile caricare direttamente il modello con: 
3. from tensorflow.keras.models import load_model 
4. model = load_model("cifar10_cnn.h5") 
evitando di riaddestrarlo. 
5. Usare la GUI per testare immagini nuove. 
 
  Consegna 
• File Python con il codice ben commentato. 
• Screenshot della GUI con almeno 3 immagini nuove testate (es. una foto di cane, una 
di macchina, una di aereo trovata online). 
• Relazione breve (max 1 pagina) con spiegazione delle scelte fatte.
'''
import tensorflow as tf
from tensorflow.keras.models import Sequential                                          # type: ignore
from tensorflow.keras.layers import Input,Dense, Flatten, Conv2D, MaxPooling2D, Dropout   # type: ignore
from tensorflow.keras.datasets import mnist, cifar10                                           # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from PIL import Image

# Carichiamo Dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Controlliamo lo shape
print(f"Training Data Shape: {x_train.shape}, Training labels shape: {y_train.shape}")
print(f"Test data shape: {x_test.shape}, Test labels shape: {y_test.shape}")

# Normalizziamo il valore del range [0,1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

x_train = x_train.reshape(-1,32,32,3) #3 perché è rgb con 3 canali
x_test = x_test.reshape(-1,32,32,3)

model = Sequential([
    Input(shape=(32, 32, 3)), #Input(shape=(32,32,3)) → dici al modello la forma dell’input. 
    Conv2D(32,padding = "same", kernel_size=(3, 3), activation='relu'), #Conv2D → filtri convoluzionali per estrarre feature dalle immagini.
    Conv2D(64,padding = "same", kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)), #MaxPooling2D → riduce la dimensione dell’immagine, mantiene le feature più importanti.
    Dropout(0.1), #Dropout → evita overfitting, spegne casualmente alcuni neuroni durante l’allenamento.
    Conv2D(128,padding = "same", kernel_size=(3, 3), activation='relu'),
    Conv2D(256,padding = "same", kernel_size=(3, 3), activation='relu'), #Chatgpt consiglia un altro conv2d a 128, anche perché
    # è un 32x32, quindi oltre rallenta e overfitta
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),
    Flatten(),#Flatten → trasforma la matrice 2D/3D in un vettore 1D per il dense layer.
    Dense(256, activation='relu'), #Dense(256, relu) → layer completamente connesso per combinare le feature.
    Dropout(0.5),
    Dense(10, activation='softmax') #Dense(10, softmax) → output finale con 10 classi, probabilità per ogni categoria.
])
#🔹 Regola pratica
# Input piccolo (32x32) → rete piccola/compatta
# Input medio (64x64) → rete media
# Input grande (224x224) → rete profonda tipo ResNet, VGG

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(
    x_train, y_train,
    epochs=15,              
    batch_size=64,
    validation_data=(x_test, y_test), #Così avrai sia history.history['accuracy'] sia history.history['val_accuracy'] e puoi confrontare overfitting.
    verbose=1
)

model.save("cifar10_cnn.h5")

print("Training accuracy per epoch:", history.history['accuracy'])
# Training accuracy per epoch: [0.3826799988746643, ognuna di queste è un epoca o epochs (noi abbiamo messo 15)
#                               0.5446599721908569, 
#                               0.6221200227737427, 
#                               0.6704999804496765, 
#                               0.6992800235748291, 
#                               0.7238600254058838, 
#                               0.7440800070762634, 
#                               0.7568600177764893, 
#                               0.7714599967002869, 
#                               0.7811200022697449, 
#                               0.7950400114059448, 
#                               0.8025400042533875, 
#                               0.8116400241851807, 
#                               0.8225799798965454, 
#                               0.8249199986457825]
