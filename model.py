import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing import image

# Create ImageDataGenerator
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)  
## rescale=1./255: Normalizes pixel values from [0–255] to [0–1], which helps neural networks train better.
## validation_split=0.2: Reserves 20% of the images for validation (testing accuracy during training).

train_gen = datagen.flow_from_directory(    ## flow_from_directory automatically assigns labels based on folder names.
    'dataset_numbers/',
    target_size=(28, 28),       ## To zoom into the image
    color_mode='grayscale',
    class_mode='categorical',
    subset='training',
    shuffle= True
)

val_gen = datagen.flow_from_directory(
    'dataset_numbers/',
    target_size=(28, 28),
    color_mode='grayscale',
    class_mode='categorical',
    subset='validation',
    shuffle= True
)

model = Sequential([   ## Initializing the model.
    Conv2D(64, (3,3), activation='relu', input_shape=(28, 28, 1)),  ## First Convolution Layer which gets 28X28 inputs and 3X3 Filtering
    MaxPooling2D((2,2)),  ## The pooling matrix is 2X2
    Conv2D(128, (3,3), activation='relu'),  ## Convolution layer with 128 nodes and 3X3 filtering.
    MaxPooling2D((2,2)),  ## 2X2 pooling for the previous feature map
    Conv2D(128, (3,3), activation='relu'),  # New deeper layer
    MaxPooling2D((2,2)),
    Flatten(),  ## Flattening the Maxpooled and sending it to the neural network
    Dense(32, activation='relu'),  ## Neural network with 32 nodes
    Dense(10, activation='softmax')  ## Output layer with 10 nodes (one for each no.)
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])                 ## Compiling the model

model.fit(train_gen, validation_data=val_gen, epochs=10)  ## Training the model



img = image.load_img('Test2.jpg', target_size=(28,28), color_mode='grayscale')
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
print("Predicted digit:", np.argmax(prediction))















