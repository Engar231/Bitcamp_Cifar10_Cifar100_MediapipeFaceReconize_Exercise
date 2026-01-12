# Importa le librerie necessarie 
import tensorflow as tf  # TensorFlow per la costruzione della rete neurale 
from tensorflow.keras import datasets, layers, models  # Importa i moduli necessari da Keras 
import matplotlib.pyplot as plt  # Per la visualizzazione delle immagini e delle previsioni 
 
# Carica il dataset CIFAR-10 
(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data() 
# x_train e y_train contengono rispettivamente le immagini di addestramento e le etichette 
# x_test e y_test contengono le immagini di test e le etichette 
 
# Normalizza le immagini a valori tra 0 e 1 
x_train = x_train.astype('float32') / 255.0  # Converte il tipo di dati in float32 e normalizza 
x_test = x_test.astype('float32') / 255.0  # Stessa operazione per i dati di test 
 
# Definiamo i nomi delle classi per il dataset CIFAR-10 
class_names = ["Aereo", "Automobile", "Uccello", "Gatto", "Cervo", "Cane", "Rana", 
"Cavallo", "Nave", "Camion"] 
 
# Crea il modello CNN 
model = models.Sequential([  # Inizializza un modello sequenziale 
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),  # Primo strato convoluzionale 
    layers.MaxPooling2D((2, 2)),  # Primo strato di pooling 
    layers.Conv2D(64, (3, 3), activation='relu'),  # Secondo strato convoluzionale 
    layers.MaxPooling2D((2, 2)),  # Secondo strato di pooling 
    layers.Conv2D(64, (3, 3), activation='relu'),  # Terzo strato convoluzionale 
    layers.Flatten(),  # Appiattisce l'output in un array monodimensionale 
    layers.Dense(64, activation='relu'),  # Strato denso con 64 neuroni e funzione di attivazione ReLU 
    layers.Dense(10, activation='softmax')  # Strato denso finale con 10 neuroni (uno per classe) e softmax
    ]) 
 
# Compila il modello 
model.compile(optimizer='adam',  # Ottimizzatore Adam 
              loss='sparse_categorical_crossentropy',  # Funzione di perdita per la classificazione 
              metrics=['accuracy'])  # Metriche da monitorare durante l'addestramento 
 
# Addestra il modello 
model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test)) 
 
# Valuta il modello 
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2) 
print('\nTest accuracy:', test_acc)  # Stampa l'accuratezza del test 
 
# Effettua alcune previsioni 
predictions = model.predict(x_test)  # Ottiene le previsioni del modello sui dati di test 
 
# Visualizza alcune previsioni 
def plot_predictions(images, predictions, true_labels): 
    plt.figure(figsize=(10, 10))  # Imposta la dimensione della figura 
    for i in range(9):  # Cicla attraverso le prime 9 immagini 
        ax = plt.subplot(3, 3, i + 1)  # Crea una griglia 3x3 di subplot 
        plt.imshow(images[i])  # Mostra l'immagine 
        predicted_label = class_names[predictions[i].argmax()]  # Nome della classe predetta 
        true_label = class_names[true_labels[i][0]]  # Nome della classe vera 
        plt.title(f'Pred: {predicted_label}, True: {true_label}')  # Mostra le etichette di previsione e vere
        plt.axis('off')  # Nasconde gli assi 
 
# Chiama la funzione per visualizzare le previsioni 
plot_predictions(x_test, predictions, y_test)  # Passa le immagini di test, le previsioni e le etichette vere 
plt.show()  # Mostra la figura
'''
1) Il valore di accuratezza risulta troppo basso a parere vostro? 

2) I risultati sul test set sono per voi performanti? 

3) È possibile migliorare la predizione del modello? 

Se avete risposto Si, No, Si, provate queste piccole strategie per migliorare le capacità della vostra 
rete neurale, altrimenti fatevi una partita a Burraco nel frattempo: 

Opzione 1: Modificare le dimensioni del kernel di convoluzione 
Questa opzione riduce il kernel da 3x3 a 2x2 negli strati convoluzionali finali, permettendo al 
modello di applicare convoluzioni anche a immagini ridotte. 
'''
# Crea un modello CNN sequenziale 
model = models.Sequential([ 
# Primo strato convoluzionale: applica 32 filtri di dimensione 3x3 con funzione di attivazione ReLU. 
# La dimensione di input dell'immagine è 32x32 pixel con 3 canali (RGB). 
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),  
# Primo strato di pooling: utilizza un filtro di 2x2 per ridurre la dimensione spaziale dell'immagine a metà. 
    layers.MaxPooling2D((2, 2)),  
# Secondo strato convoluzionale: applica 64 filtri di dimensione 3x3 con funzione di attivazione ReLU. 
    layers.Conv2D(64, (3, 3), activation='relu'),  
# Secondo strato di pooling: riduce nuovamente la dimensione spaziale dell'immagine a metà. 
    layers.MaxPooling2D((2, 2)),  
# Terzo strato convoluzionale: applica 128 filtri con un kernel di 2x2 (più piccolo rispetto ai precedenti strati). 
# La funzione di attivazione ReLU introduce non linearità. 
    layers.Conv2D(128, (2, 2), activation='relu'),  
# Terzo strato di pooling: riduce ulteriormente la dimensione spaziale dell'immagine. 
    layers.MaxPooling2D((2, 2)),   
# Quarto strato convoluzionale: applica 128 filtri con un kernel di 2x2 e attivazione ReLU. 
    layers.Conv2D(128, (2, 2), activation='relu'), 
# Strato di flattening: converte l'output 3D del livello convoluzionale in un array monodimensionale. 
    layers.Flatten(),  
# Strato completamente connesso: 128 neuroni, funzione di attivazione ReLU per l'apprendimento di rappresentazioni complesse. 
    layers.Dense(128, activation='relu'), 
# Strato finale di output: 10 neuroni con attivazione softmax per classificare in 10 classi di output (probabilità per ciascuna classe). 
    layers.Dense(10, activation='softmax') 
]) 
# Compila il modello 
model.compile(optimizer='adam',  # Ottimizzatore Adam 
              loss='sparse_categorical_crossentropy',  # Funzione di perdita per la classificazione 
              metrics=['accuracy'])  # Metriche da monitorare durante l'addestramento 
 
# Addestra il modello 
model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test)) 
 
# Valuta il modello 
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2) 
print('\nTest accuracy:', test_acc)  # Stampa l'accuratezza del test 
 
# Effettua alcune previsioni 
predictions = model.predict(x_test)  # Ottiene le previsioni del modello sui dati di test 
 
# Visualizza alcune previsioni 
def plot_predictions(images, predictions, true_labels): 
    plt.figure(figsize=(10, 10))  # Imposta la dimensione della figura 
    for i in range(9):  # Cicla attraverso le prime 9 immagini 
        ax = plt.subplot(3, 3, i + 1)  # Crea una griglia 3x3 di subplot 
        plt.imshow(images[i])  # Mostra l'immagine 
        predicted_label = class_names[predictions[i].argmax()]  # Nome della classe predetta 
        true_label = class_names[true_labels[i][0]]  # Nome della classe vera 
        plt.title(f'Pred: {predicted_label}, True: {true_label}')  # Mostra le etichette di previsione e vere
        plt.axis('off')  # Nasconde gli assi 
 
# Chiama la funzione per visualizzare le previsioni 
plot_predictions(x_test, predictions, y_test)  # Passa le immagini di test, le previsioni e le etichette vere 
plt.show()  # Mostra la figura
'''
Spiegazione: Ridurre il kernel da 3x3 a 2x2 per gli strati finali permette di mantenere la convoluzione 
senza ridurre troppo le dimensioni residue delle immagini, evitando errori di dimensione. 
 
Opzione 2: Utilizzare padding="same" 
Questa opzione aggiunge il parametro padding="same" per mantenere le dimensioni dell'immagine 
costanti dopo ogni convoluzione. 
'''
# Crea un modello CNN sequenziale 
model = models.Sequential([ 
     
# Primo strato convoluzionale: applica 32 filtri di dimensione 3x3 con funzione di attivazione ReLU. 
# La dimensione di input dell'immagine è 32x32 pixel con 3 canali (RGB). 
    layers.Conv2D(32, (3, 3), activation='relu', padding="same", input_shape=(32, 32, 3)), 
# Primo strato di pooling: utilizza un filtro di 2x2 per ridurre la dimensione spaziale dell'immagine a metà. 
    layers.MaxPooling2D((2, 2)), 
# Secondo strato convoluzionale: applica 64 filtri di dimensione 3x3 con funzione di attivazione ReLU. 
    layers.Conv2D(64, (3, 3), padding="same", activation='relu'), 
# Secondo strato di pooling: riduce nuovamente la dimensione spaziale dell'immagine a metà. 
    layers.MaxPooling2D((2, 2)), 
# Terzo strato convoluzionale: applica 128 filtri con un kernel di 2x2 (più piccolo rispetto ai precedenti strati). 
# La funzione di attivazione ReLU introduce non linearità. 
    layers.Conv2D(128, (2, 2), padding="same", activation='relu'),   
# Terzo strato di pooling: riduce ulteriormente la dimensione spaziale dell'immagine. 
    layers.MaxPooling2D((2, 2)),  
# Quarto strato convoluzionale: applica 128 filtri con un kernel di 2x2 e attivazione ReLU. 
    layers.Conv2D(128, (2, 2), padding="same", activation='relu'),  
# Strato di flattening: converte l'output 3D del livello convoluzionale in un array monodimensionale. 
    layers.Flatten(), 
# Strato completamente connesso: 128 neuroni, funzione di attivazione ReLU per l'apprendimento di rappresentazioni complesse. 
    layers.Dense(128, activation='relu'),    
# Strato finale di output: 10 neuroni con attivazione softmax per classificare in 10 classi di output (probabilità per ciascuna classe). 
    layers.Dense(10, activation='softmax') 
])

# Compila il modello 
model.compile(optimizer='adam',  # Ottimizzatore Adam 
              loss='sparse_categorical_crossentropy',  # Funzione di perdita per la classificazione 
              metrics=['accuracy'])  # Metriche da monitorare durante l'addestramento 
 
# Addestra il modello 
model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test)) 
 
# Valuta il modello 
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2) 
print('\nTest accuracy:', test_acc)  # Stampa l'accuratezza del test 
 
# Effettua alcune previsioni 
predictions = model.predict(x_test)  # Ottiene le previsioni del modello sui dati di test 
 
# Visualizza alcune previsioni 
def plot_predictions(images, predictions, true_labels): 
    plt.figure(figsize=(10, 10))  # Imposta la dimensione della figura 
    for i in range(9):  # Cicla attraverso le prime 9 immagini 
        ax = plt.subplot(3, 3, i + 1)  # Crea una griglia 3x3 di subplot 
        plt.imshow(images[i])  # Mostra l'immagine 
        predicted_label = class_names[predictions[i].argmax()]  # Nome della classe predetta 
        true_label = class_names[true_labels[i][0]]  # Nome della classe vera 
        plt.title(f'Pred: {predicted_label}, True: {true_label}')  # Mostra le etichette di previsione e vere
        plt.axis('off')  # Nasconde gli assi 
 
# Chiama la funzione per visualizzare le previsioni 
plot_predictions(x_test, predictions, y_test)  # Passa le immagini di test, le previsioni e le etichette vere 
plt.show()  # Mostra la figura
'''
Spiegazione: padding="same" assicura che l'output di ogni strato convoluzionale abbia le stesse 
dimensioni dell'input, mantenendo una risoluzione più alta e prevenendo la riduzione eccessiva 
delle dimensioni. 
 
Opzione 3: combinare tra loro le due opzioni precedenti 

È possibile combinare i due modelli per sfruttare i vantaggi di entrambe le architetture, ma bisogna 
decidere quali caratteristiche mantenere da ciascuno. Ecco alcuni punti di fusione possibili: 

1. Dimensioni del kernel: Il primo modello usa un kernel di 2x2 per i livelli convoluzionali 
successivi al primo, mentre il secondo modello mantiene kernel di 3x3 in tutti gli strati 
convoluzionali. È possibile scegliere se mantenere il kernel 2x2 per alcuni strati o utilizzare 
3x3 in tutti, a seconda delle caratteristiche desiderate. 

2. Padding: Il secondo modello usa padding="same" per preservare le dimensioni dell’output. 
Se desideri combinare i modelli, mantenere padding="same" può risultare utile per 
preservare informazioni spaziali, a meno che non sia necessaria una riduzione maggiore nelle 
dimensioni dell'immagine. 

3. Numero di filtri: Entrambi i modelli usano 32, 64, e 128 filtri nei vari strati. Questa 
configurazione può essere mantenuta poiché permette di aumentare progressivamente la 
complessità del modello. 

Questo è un esempio di modello che combina le caratteristiche di entrambi: 
'''
# Crea un modello CNN sequenziale combinato 
model = models.Sequential([ 
     
# Primo strato convoluzionale: 32 filtri, kernel 3x3, attivazione ReLU, padding "same" 
    layers.Conv2D(32, (3, 3), activation='relu', padding="same", input_shape=(32, 32, 3)), 
# Primo strato di pooling: 2x2 per ridurre la dimensione spaziale 
    layers.MaxPooling2D((2, 2)),   
# Secondo strato convoluzionale: 64 filtri, kernel 3x3, attivazione ReLU, padding "same" 
    layers.Conv2D(64, (3, 3), activation='relu', padding="same"),    
# Secondo strato di pooling: 2x2 per ridurre ulteriormente la dimensione spaziale 
    layers.MaxPooling2D((2, 2)),    
# Terzo strato convoluzionale: 128 filtri, kernel 2x2, attivazione ReLU, padding "same" 
     layers.Conv2D(128, (2, 2), activation='relu', padding="same"),  
# Terzo strato di pooling: 2x2 per ulteriore riduzione dimensionale 
    layers.MaxPooling2D((2, 2)),  
# Quarto strato convoluzionale: 128 filtri, kernel 2x2, attivazione ReLU, padding "same" 
    layers.Conv2D(128, (2, 2), activation='relu', padding="same"), 
# Strato di flattening per passare ai livelli completamente connessi 
    layers.Flatten(), 
# Strato denso con 128 neuroni e attivazione ReLU 
    layers.Dense(128, activation='relu'), 
# Strato finale: 10 neuroni con attivazione softmax per classificare in 10 categorie 
    layers.Dense(10, activation='softmax') 
])
# Compila il modello 
model.compile(optimizer='adam',  # Ottimizzatore Adam 
              loss='sparse_categorical_crossentropy',  # Funzione di perdita per la classificazione 
              metrics=['accuracy'])  # Metriche da monitorare durante l'addestramento 
 
# Addestra il modello 
model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test)) 
 
# Valuta il modello 
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2) 
print('\nTest accuracy:', test_acc)  # Stampa l'accuratezza del test 
 
# Effettua alcune previsioni 
predictions = model.predict(x_test)  # Ottiene le previsioni del modello sui dati di test 
 
# Visualizza alcune previsioni 
def plot_predictions(images, predictions, true_labels): 
    plt.figure(figsize=(10, 10))  # Imposta la dimensione della figura 
    for i in range(9):  # Cicla attraverso le prime 9 immagini 
        ax = plt.subplot(3, 3, i + 1)  # Crea una griglia 3x3 di subplot 
        plt.imshow(images[i])  # Mostra l'immagine 
        predicted_label = class_names[predictions[i].argmax()]  # Nome della classe predetta 
        true_label = class_names[true_labels[i][0]]  # Nome della classe vera 
        plt.title(f'Pred: {predicted_label}, True: {true_label}')  # Mostra le etichette di previsione e vere
        plt.axis('off')  # Nasconde gli assi 
 
# Chiama la funzione per visualizzare le previsioni 
plot_predictions(x_test, predictions, y_test)  # Passa le immagini di test, le previsioni e le etichette vere 
plt.show()  # Mostra la figura