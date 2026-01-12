'''
In questo esempio, creiamo una rete neurale feedforward (FNN) per risolvere un problema di 
regressione. Usiamo la funzione di attivazione ReLU negli strati nascosti e un singolo neurone di 
output con attivazione lineare per un risultato continuo. 
'''
# Importiamo le librerie necessarie 
import tensorflow as tf 
from tensorflow.keras.models import Sequential 
from tensorflow.keras.layers import Dense 
# Importiamo numpy per generare dati di esempio 
import numpy as np 
np.random.seed(0) 
# Generiamo dati di esempio 
X_train = np.random.rand(100, 3)  # 100 campioni, 3 caratteristiche per ciascun campione 
y_train = np.random.randint(2, size=100)  # 100 etichette di output binarie (0 o 1) 
# Creiamo il modello sequenziale, che ci permette di aggiungere gli strati uno dopo l'altro 
model = Sequential() 
# Aggiungiamo il primo strato nascosto, con 16 neuroni e funzione di attivazione ReLU 
model.add(Dense(16, input_dim=3, activation='relu')) 
# input_dim=3 indica che ci sono 3 caratteristiche di input per ciascun campione 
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