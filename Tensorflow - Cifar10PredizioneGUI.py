import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from tensorflow.keras.models import load_model                                        # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

#_____________________________________________Lista della classe di Cifar100_____________________________________________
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
 
r'''
img = Image.open(r'C:\Users\Calfi\Desktop\Python BitCamp\Python\B.jpg')
img = img.resize((32,32))
img = img.convert("RGB")  # assicura 3 canali
img_array = np.array(img)
img_array = img_array.astype('float32') / 255.0
img_array = img_array.reshape(-1,32,32,3)

#plt.imshow(img_array[0, :, :,0]) Qui ha colori limitati
plt.imshow(img_array[0]) #consiglio chatgpt
plt.title("Preprocessing Cifar10")
plt.show()

model = load_model('cifar100_model.h5') #con Cifar10 abbiamo dei limiti, e quindi non trovava alcune immagini. ora sgama quasi tutti
modelviego = load_model('cifar100_model_opt.h5')
predictions = model.predict(img_array)
predictions_class = np.argmax(predictions, axis=1)
print("Predizione Classe", labels[int(predictions_class[0])])
'''
#_____________________________________________Modelli caricati fuori il GUI_____________________________________________
model = load_model('cifar100_model.h5') #con Cifar10 abbiamo dei limiti, e quindi non trovava alcune immagini. ora sgama quasi tutti
modelviego = load_model('cifar100_model_opt.h5')


root = tk.Tk()
root.title("Tensorflow Cifar10")
root.geometry("800x300")
root.configure(bg="black")
#_____________________________________________FONT_____________________________________________
font_sub = ("Segoe UI", 10, "italic")
font_title = ("Segoe UI", 16, "bold italic")
font_btn = ("Segoe UI", 12, "bold")
# Frame per titolo e sottotitolo
title_frame = tk.Frame(root, bg="black")
title_frame.place(x=5, y=5)
# Titolo
sottotitolo = tk.Label(title_frame, text="BitCamp Presenta:", bg="black", fg="white", font=font_sub)
sottotitolo.pack(anchor="nw", pady=1,padx=20)


titolo = tk.Label(title_frame, text="Cifar10 - Predizione", bg="black", fg="white", font=font_title)
titolo.pack(anchor="center", pady=2,padx=20)

# Frame: immagini affiancate
frame_imgs = tk.Frame(root, bg="black")
frame_imgs.pack(pady=15)

left_label = tk.Label(frame_imgs, bg="black")   # immagine originale
left_label.grid(row=0, column=0, padx=12)

right_label = tk.Label(frame_imgs, bg="black")  # immagine "vista" dal modello (32x32 upscalata)
right_label.grid(row=0, column=1, padx=12)

# Label risultato in basso, sotto entrambe
result_label = tk.Label(root, text="", bg="black", fg="cyan", font=("Segoe UI", 12, "bold"))
result_label.pack(pady=10)


#_____________________________________________FUNZIONE CARICA IMMAGINE_____________________________________________
def carica_immagine():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg;*.jpeg;*.png")]
    )
    if not file_path:
        return
    
    try:
        # Carica immagine originale (per display a sinistra)
        img_orig = Image.open(file_path).convert("RGB")
        img_display = img_orig.resize((128, 128))
        img_tk = ImageTk.PhotoImage(img_display)
        left_label.configure(image=img_tk)
        left_label.image = img_tk

        # Preprocess (32x32 per modello)
        img_32 = img_orig.resize((32, 32))
        img_array = np.array(img_32).astype("float32") / 255.0
        img_array = img_array.reshape(1, 32, 32, 3)

        # Mostra immagine "vista dal modello" a destra (upscalata per confronto)
        img_proc_disp = img_32.resize((128, 128), Image.NEAREST)
        img_proc_tk = ImageTk.PhotoImage(img_proc_disp)
        right_label.configure(image=img_proc_tk)
        right_label.image = img_proc_tk

        # Predizione
        predictions = model.predict(img_array)
        predictions_class = int(np.argmax(predictions, axis=1)[0])
        conf = float(np.max(predictions)) * 100

        result_label.configure(
            text=f"Predizione Classe: {labels[predictions_class]} ({conf:.1f}%)"
        )

    except Exception as e:
        messagebox.showerror("Errore", f"Problema con l'immagine:\n{e}")


# Bottone
btn_carica = tk.Button(root, text="📂 Carica Immagine", command=carica_immagine,
                       font=font_btn, bg="black", fg="white")
btn_carica.pack(pady=20)

root.mainloop()