'''
In quest’ultimo esempio si mostra come costruire e addestrare una rete neurale artificiale utilizzando 
TensorFlow e Keras per un problema di classificazione binaria. Vengono generati 4.000 campioni 
con 5 caratteristiche ciascuno e il modello utilizza due strati nascosti con ReLU, culminando in uno 
strato di output sigmoide. Durante l'addestramento, vengono monitorati il valore della loss, l'errore 
medio assoluto e l'accuratezza per valutare le prestazioni del modello. 
'''
# Importiamo le librerie necessarie 
import tensorflow as tf 
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Dense 
# Importiamo numpy per generare dati di esempio 
import numpy as np 
np.random.seed(0) 
# Generiamo dati di esempio 
X_train = np.random.rand(4000, 5)  # 4000 campioni, 5 caratteristiche per ciascun campione 
y_train = np.random.randint(2, size=4000)  # 4000 etichette di output binarie (0 o 1) 
# Creiamo il modello sequenziale, che ci permette di aggiungere gli strati uno dopo l'altro 
model = Sequential() 
# Aggiungiamo il primo strato nascosto, con 16 neuroni e funzione di attivazione ReLU 
model.add(Dense(16, input_dim=5, activation='relu')) 
# input_dim=5 indica che ora ci sono 5 caratteristiche di input per ciascun campione 
# Aggiungiamo un secondo strato nascosto, sempre con funzione di attivazione ReLU 
model.add(Dense(8, activation='relu')) 
# Questo strato ha 8 neuroni; non serve specificare input_dim poiché lo deduce dallo strato precedente 
# Aggiungiamo lo strato di output con 1 neurone e funzione di attivazione sigmoide 
model.add(Dense(1, activation='sigmoid')) 
# Usiamo la funzione 'sigmoid' poiché ci serve una probabilità tra 0 e 1 per la classificazione binaria 
# Compiliamo il modello specificando il metodo di ottimizzazione, la funzione di perdita e le metriche 
model.compile(optimizer='adam', loss='binary_crossentropy', 
metrics=['mean_absolute_error', 'accuracy']) 
# Aggiungiamo 'mean_absolute_error' per monitorare l'errore medio assoluto oltre a 
'accuracy' 
# Addestriamo il modello sui dati di esempio e salviamo il risultato nel parametro `history` 
history = model.fit(X_train, y_train, epochs=10, batch_size=8, verbose=1) 
# epochs=10 significa che il modello vedrà i dati 10 volte 
# batch_size=8 indica che gli aggiornamenti dei pesi vengono fatti ogni 8 campioni 
# Mostriamo i valori di loss, mean_absolute_error e accuracy per ogni epoca 
print("\nRisultati di loss, mean_absolute_error e accuracy per ogni epoca:") 
for epoch in range(10): 
    print(f"Epoca {epoch + 1} - Loss: {history.history['loss'][epoch]:.4f}, " 
    f"Mean Absolute Error: {history.history['mean_absolute_error'][epoch]:.4f}," 
    f"Accuracy: {history.history['accuracy'][epoch]:.4f}")