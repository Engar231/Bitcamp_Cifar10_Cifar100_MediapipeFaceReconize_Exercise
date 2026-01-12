import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model                                        # type: ignore
from tensorflow.keras.layers import Input,Dense, Flatten, Conv2D, MaxPooling2D, Dropout           # type: ignore
from tensorflow.keras.datasets import mnist, cifar10                                              # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from PIL import Image
#PREDIZIONE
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

model = load_model('cifar100_model.h5')
modelviego = load_model('cifar100_model_opt.h5')
predictions = model.predict(img_array)
predictions_class = np.argmax(predictions, axis=1)
print("Predizione Classe", labels[int(predictions_class[0])])