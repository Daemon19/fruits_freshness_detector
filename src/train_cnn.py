import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

def build_model(num_classes):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
    base_model.trainable = False # Freeze base model for quick training
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    train_dir = '../dataset/Train'
    test_dir = '../dataset/Test'
    
    # Automatically get all classes from the Train directory
    classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    
    # Check if directories exist
    if not classes or not os.path.exists(os.path.join(train_dir, classes[0])):
        print("Dataset not found at expected path. Please ensure dataset/Train and dataset/Test exist.")
        return

    train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, width_shift_range=0.2, height_shift_range=0.2, horizontal_flip=True)
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(128, 128),
        batch_size=32,
        classes=classes,
        class_mode='categorical'
    )

    validation_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(128, 128),
        batch_size=32,
        classes=classes,
        class_mode='categorical'
    )

    num_classes = len(classes)
    model = build_model(num_classes)

    print("Training model...")
    # Train for just 2 epochs for speed in demonstration, would be more in prod
    model.fit(
        train_generator,
        steps_per_epoch=max(1, train_generator.samples // train_generator.batch_size),
        validation_data=validation_generator,
        validation_steps=max(1, validation_generator.samples // validation_generator.batch_size),
        epochs=3
    )

    # Save Native Keras Model
    os.makedirs('models', exist_ok=True)
    keras_model_path = 'models/fruit_quality_model.keras'
    model.save(keras_model_path)
    print(f"Native model saved to {keras_model_path}")

    tfjs_export_path = '../webapp/models/cnn_tfjs'
    os.makedirs(tfjs_export_path, exist_ok=True)
    
    # Save a little metadata JSON so JS knows class mapping
    import json
    with open(os.path.join(tfjs_export_path, 'classes.json'), 'w') as f:
        json.dump(classes, f)

if __name__ == '__main__':
    main()
