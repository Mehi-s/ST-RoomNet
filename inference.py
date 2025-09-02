import os
import cv2
import tensorflow as tf
import numpy as np
import argparse
import matplotlib.pyplot as plt
from spatial_transformer import ProjectiveTransformer
from tensorflow.keras.applications.convnext import ConvNeXtTiny, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense

def main():
    parser = argparse.ArgumentParser(description='Run inference on a single image.')
    parser.add_argument('--weights', required=True, help='Path to the model weights file.')
    parser.add_argument('--image', required=True, help='Path to the input image.')
    args = parser.parse_args()

    # Define the model
    ref_img = tf.io.read_file('ref_img2.png')
    ref_img = tf.io.decode_png(ref_img)
    ref_img = tf.cast(ref_img, tf.float32) / 51.0
    ref_img = ref_img[tf.newaxis,...]

    base_model = ConvNeXtTiny(include_top=False, weights=None, input_shape=(400, 400, 3), pooling='avg')
    theta = Dense(8)(base_model.output)
    stl = ProjectiveTransformer((400, 400)).transform(ref_img, theta)
    model = Model(base_model.input, stl)

    # Load the weights
    model.load_weights(args.weights)

    # Load and preprocess the image
    img = cv2.imread(args.image)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_for_display = cv2.resize(img, (400, 400))
    img = img_for_display[tf.newaxis,...]
    img = preprocess_input(img)

    # Predict
    out = model.predict(img)
    out = np.rint(out[0,:,:,0])

    # Save the output image
    output_filename = os.path.splitext(os.path.basename(args.image))[0] + '_layout.png'
    plt.imsave(output_filename, out, vmin=1, vmax=5, cmap='gray')
    print(f"Saved output to {output_filename}")

    # Display images
    plt.figure('output')
    plt.imshow(out, vmin = 1, vmax= 5)
    plt.title('Output Layout')

    plt.figure('input')
    plt.imshow(img_for_display)
    plt.title('Input Image')

    plt.show()


if __name__ == '__main__':
    main()
