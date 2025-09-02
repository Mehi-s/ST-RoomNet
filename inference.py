# stn_projective_with_ref.py
import os
import argparse
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.applications.convnext import ConvNeXtTiny, preprocess_input

class ProjectiveTransformer(tf.keras.layers.Layer):
    def __init__(self, output_size, **kwargs):
        super().__init__(**kwargs)
        self.out_h, self.out_w = output_size

    @staticmethod
    def _make_homography(theta):
        B = tf.shape(theta)[0]
        ones = tf.ones([B, 1], dtype=tf.float32)
        h_rows = [
            theta[:, 0:3],
            theta[:, 3:6],
            tf.concat([theta[:, 6:8], ones], axis=1)
        ]
        H = tf.stack([
            tf.reshape(h_rows[0], [B, 3]),
            tf.reshape(h_rows[1], [B, 3]),
            tf.reshape(h_rows[2], [B, 3])
        ], axis=1)
        return H

    def call(self, inputs, theta):
        image, ref_img = inputs 
        return self._transform(image, theta, ref_img)

    def _transform(self, image, theta, ref_img):
        B = tf.shape(image)[0]
        H_in = tf.cast(tf.shape(image)[1], tf.float32)
        W_in = tf.cast(tf.shape(image)[2], tf.float32)
        C = tf.shape(image)[3]
        out_h, out_w = self.out_h, self.out_w

        xs = tf.linspace(0.0, out_w - 1.0, out_w)
        ys = tf.linspace(0.0, out_h - 1.0, out_h)
        xs, ys = tf.meshgrid(xs, ys)
        xs_flat = tf.reshape(xs, [-1])
        ys_flat = tf.reshape(ys, [-1])
        ones = tf.ones_like(xs_flat)

        grid = tf.stack([xs_flat, ys_flat, ones], axis=0) 
        N = tf.shape(xs_flat)[0]

        Hmat = self._make_homography(theta)
        Hinv = tf.linalg.inv(Hmat)

        grid = tf.expand_dims(grid, axis=0)       
        grid = tf.tile(grid, [B, 1, 1])        
        src_hom = tf.linalg.matmul(Hinv, grid)    

        src_x = src_hom[:, 0, :] / (src_hom[:, 2, :] + 1e-8)
        src_y = src_hom[:, 1, :] / (src_hom[:, 2, :] + 1e-8)

        src_x = tf.clip_by_value(src_x, 0.0, W_in - 1.0)
        src_y = tf.clip_by_value(src_y, 0.0, H_in - 1.0)

        x0 = tf.floor(src_x)
        x1 = x0 + 1
        y0 = tf.floor(src_y)
        y1 = y0 + 1

        x0_safe = tf.clip_by_value(x0, 0.0, W_in - 1.0)
        x1_safe = tf.clip_by_value(x1, 0.0, W_in - 1.0)
        y0_safe = tf.clip_by_value(y0, 0.0, H_in - 1.0)
        y1_safe = tf.clip_by_value(y1, 0.0, H_in - 1.0)

        x0_int = tf.cast(x0_safe, tf.int32)
        x1_int = tf.cast(x1_safe, tf.int32)
        y0_int = tf.cast(y0_safe, tf.int32)
        y1_int = tf.cast(y1_safe, tf.int32)

        batch_idx = tf.reshape(tf.range(B), (B, 1))
        batch_idx = tf.tile(batch_idx, [1, N])

        def gather_at(x_idx, y_idx):
            stacked = tf.stack([tf.reshape(batch_idx, [-1]),
                                tf.reshape(y_idx, [-1]),
                                tf.reshape(x_idx, [-1])], axis=1)
            vals = tf.gather_nd(image, stacked)
            return tf.reshape(vals, [B, N, C])

        Ia = gather_at(x0_int, y0_int)
        Ib = gather_at(x0_int, y1_int)
        Ic = gather_at(x1_int, y0_int)
        Id = gather_at(x1_int, y1_int)

        wa = (x1 - src_x) * (y1 - src_y)
        wb = (x1 - src_x) * (src_y - y0)
        wc = (src_x - x0) * (y1 - src_y)
        wd = (src_x - x0) * (src_y - y0)

        wa = tf.expand_dims(wa, -1)
        wb = tf.expand_dims(wb, -1)
        wc = tf.expand_dims(wc, -1)
        wd = tf.expand_dims(wd, -1)

        out = wa * Ia + wb * Ib + wc * Ic + wd * Id
        out = tf.reshape(out, [B, out_h, out_w, C])
        return out

def build_model(ref_img, output_size=(400,400)):
    base_model = ConvNeXtTiny(include_top=False, weights=None,
                              input_shape=(400,400,3), pooling='avg')
    theta = Dense(8, name='theta')(base_model.output)

    transformer = ProjectiveTransformer(output_size)
    transformed = transformer([base_model.input, ref_img], theta)

    model = Model(inputs=base_model.input, outputs=transformed)
    return model


def main():
    parser = argparse.ArgumentParser(description='Run inference with Projective STN + reference image.')
    parser.add_argument('--weights', required=True, help='Path to weights.')
    parser.add_argument('--image', required=True, help='Path to input image.')
    args = parser.parse_args()

    out_h, out_w = 400, 400

    ref_img = tf.io.read_file('ref_img2.png')
    ref_img = tf.io.decode_png(ref_img, channels=3)
    ref_img = tf.image.resize(ref_img, (out_h, out_w))
    ref_img = tf.cast(ref_img, tf.float32) / 255.0
    ref_img = ref_img[tf.newaxis, ...]

    model = build_model(ref_img, output_size=(out_h, out_w))
    model.load_weights(args.weights)

    img_bgr = cv2.imread(args.image)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (out_w, out_h))
    x = np.expand_dims(img_resized.astype(np.float32), axis=0)
    x_pre = preprocess_input(x)
    
    out = model.predict(x_pre)
    out_img = np.clip(out[0], 0, 1)

    output_filename = os.path.splitext(os.path.basename(args.image))[0] + '_stn.png'
    plt.imsave(output_filename, out_img)
    print(f"Saved output to {output_filename}")

    plt.figure('Output')
    plt.imshow(out_img)
    plt.title('Warped Image')

    plt.figure('Input')
    plt.imshow(img_resized)
    plt.title('Input')

    plt.figure('Reference')
    plt.imshow(ref_img[0])
    plt.title('Reference')

    plt.show()

if __name__ == '__main__':
    main()
