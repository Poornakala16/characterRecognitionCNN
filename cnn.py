# -*- coding: utf-8 -*-
# Handwritten Character Recognition with EMNIST (Balanced) + Tkinter GUI
# Requires: tensorflow 1.x, pillow, numpy, matplotlib, python-mnist, scikit-learn, pyperclip

from __future__ import print_function
import os
from tkinter import *
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
import numpy as np
import pyperclip
from IPython import get_ipython

import warnings
warnings.filterwarnings("ignore")

# ====== CONFIG ======
EMNIST_DIR = r"C:\Users\harip\Downloads\New folder\New folder\image.png"
MODEL_DIR = "model"
MODEL_CKPT = os.path.join(MODEL_DIR, "cnn_model.ckpt")
SAVED_MODEL_TO_RESTORE = MODEL_CKPT  # change if you have another checkpoint name

# ====== PREPROCESSING ======
def input_emnist(st):
    """
    Load image from path `st`, center-pad/resize to 28x28, normalize to [0,1],
    and return both the flattened (784,) array and images for display.
    """
    im_open = Image.open(st)
    im = im_open.convert("L")  # grayscale 'L' (single channel)

    width = float(im.size[0])
    height = float(im.size[1])

    newImage = Image.new("L", (28, 28), (255,))  # white canvas

    # Choose resampling to be compatible with newer Pillow
    try:
        RESAMPLE = Image.Resampling.LANCZOS
    except AttributeError:
        RESAMPLE = Image.ANTIALIAS

    if width > height:
        # Fit width to 28, preserve aspect
        nheight = int(round((28.0 / width * height), 0))
        if nheight == 0:
            nheight = 1
        img = im.resize((28, nheight), RESAMPLE).filter(ImageFilter.SHARPEN)
        wtop = int(round(((28 - nheight) / 2), 0))
        newImage.paste(img, (0, wtop))
    else:
        # Fit height to 28, preserve aspect
        nwidth = int(round((28.0 / height * width), 0))
        if nwidth == 0:
            nwidth = 1
        img = im.resize((nwidth, 28), RESAMPLE).filter(ImageFilter.SHARPEN)
        wleft = int(round(((28 - nwidth) / 2), 0))
        newImage.paste(img, (wleft, 0))

    # Normalize pixels (invert like MNIST convention white bg, dark ink)
    tv = list(newImage.getdata())
    tva = [(255 - x) * 1.0 / 255.0 for x in tv]  # to [0,1], darker ink -> higher value

    # Simple threshold to remove faint background
    for i in range(len(tva)):
        if tva[i] <= 0.45:
            tva[i] = 0.0

    n_image = np.array(tva, dtype=np.float32)        # shape (784,)
    rn_image = n_image.reshape(28, 28)               # for visualization

    # Display (optional)
    plt.imshow(im_open)
    plt.title("Input Image")
    plt.axis('off')
    plt.show()

    plt.imshow(newImage, cmap='gray')
    plt.title("Rescaled Image")
    plt.axis('off')
    plt.show()

    plt.imshow(rn_image, cmap='gray')
    plt.title("Normalized Image")
    plt.axis('off')
    plt.show()

    return n_image, im_open, newImage

# ====== MODEL / TRAINING / PREDICTION ======
def model_predict(n_image):
    """
    Loads EMNIST (balanced), builds a small CNN (TF1.x), trains or restores,
    and predicts the class of the provided flattened (784,) image.
    Returns (message_string, predicted_label_index).
    """
    from mnist import MNIST  # python-mnist
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

    # --- Load EMNIST data ---
    emnist = MNIST(EMNIST_DIR)
    emnist.select_emnist('balanced')  # 47 classes in EMNIST Balanced

    # Try to use variables previously stored in IPython (optional)
    images = labels = testIM = testLAB = None
    try:
        get_ipython().magic("store -r n_images")
        get_ipython().magic("store -r n_labels")
        get_ipython().magic("store -r testIM")
        get_ipython().magic("store -r testLAB")
    except Exception:
        pass

    if images is None or labels is None or testIM is None or testLAB is None:
        images, labels = emnist.load_training()
        testIM, testLAB = emnist.load_testing()
        images = np.array(images, dtype=np.float32)
        labels = np.array(labels, dtype=np.int32)
        testIM = np.array(testIM, dtype=np.float32)
        testLAB = np.array(testLAB, dtype=np.int32)
        # Optionally store to IPython for reuse
        try:
            get_ipython().magic("store n_images")
            get_ipython().magic("store n_labels")
            get_ipython().magic("store testIM")
            get_ipython().magic("store testLAB")
        except Exception:
            pass

    # --- Scale to [0,1] ---
    scaler = MinMaxScaler()
    scaler.fit(images)
    train_images = scaler.transform(images)

    scaler.fit(testIM)
    test_images = scaler.transform(testIM)

    # --- One-hot labels ---
    enc = OneHotEncoder(sparse=False)
    shaped_n_labels = labels.reshape(-1, 1)
    enc.fit(shaped_n_labels)
    train_labels = enc.transform(shaped_n_labels)  # (N, num_classes)

    shaped_testLAB = testLAB.reshape(-1, 1)
    test_labels = enc.transform(shaped_testLAB)

    NUM_CLASSES = train_labels.shape[1]  # Expect 47 for EMNIST Balanced

    # --- Build TF1 graph ---
    tf.reset_default_graph()

    def init_weights(shape):
        init_random_dist = tf.truncated_normal(shape, stddev=0.1)
        return tf.Variable(init_random_dist)

    def init_bias(shape):
        init_bias_vals = tf.constant(0.1, shape=shape)
        return tf.Variable(init_bias_vals)

    def conv2d(x, W):
        # x: [batch, H, W, C], W: [fh, fw, Cin, Cout]
        return tf.nn.conv2d(x, W, strides=[1, 1, 1, 1], padding="SAME")

    def max_pool_2by2(x):
        return tf.nn.max_pool(x, ksize=[1, 2, 2, 1],
                              strides=[1, 2, 2, 1], padding='SAME')

    def convolutional_layer(input_x, shape):
        W = init_weights(shape)
        b = init_bias([shape[3]])
        return tf.nn.relu(conv2d(input_x, W) + b)

    def normal_full_layer(input_layer, size):
        input_size = int(input_layer.get_shape()[1])
        W = init_weights([input_size, size])
        b = init_bias([size])
        return tf.matmul(input_layer, W) + b

    # Placeholders
    x = tf.placeholder(tf.float32, shape=[None, 784])
    y_true = tf.placeholder(tf.float32, shape=[None, NUM_CLASSES])
    keep_prob = tf.placeholder(tf.float32)

    x_image = tf.reshape(x, [-1, 28, 28, 1])

    # CNN
    convo_1 = convolutional_layer(x_image, shape=[5, 5, 1, 32])
    convo_1_pool = max_pool_2by2(convo_1)

    convo_2 = convolutional_layer(convo_1_pool, shape=[5, 5, 32, 64])
    convo_2_pool = max_pool_2by2(convo_2)

    convo_flat = tf.reshape(convo_2_pool, [-1, 7 * 7 * 64])
    full_layer_one = tf.nn.relu(normal_full_layer(convo_flat, 1024))

    full_one_dropout = tf.nn.dropout(full_layer_one, keep_prob=keep_prob)

    y_pred = normal_full_layer(full_one_dropout, NUM_CLASSES)

    # Loss / Optimizer / Metrics
    cross_entropy = tf.reduce_mean(
        tf.nn.softmax_cross_entropy_with_logits(labels=y_true, logits=y_pred)
    )
    optimizer = tf.train.AdamOptimizer(learning_rate=0.001)
    train_step = optimizer.minimize(cross_entropy)

    correct_pred = tf.equal(tf.argmax(y_pred, 1), tf.argmax(y_true, 1))
    accuracy = tf.reduce_mean(tf.cast(correct_pred, tf.float32))

    # Training or restoring
    saver = tf.train.Saver()
    steps = 5000
    batch_size = 120

    if not os.path.isdir(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())

        restored = False
        if os.path.exists(SAVED_MODEL_TO_RESTORE + ".index"):
            try:
                saver.restore(sess, SAVED_MODEL_TO_RESTORE)
                restored = True
                print("Restored model from:", SAVED_MODEL_TO_RESTORE)
            except Exception as e:
                print("Restore failed, training from scratch. Reason:", e)

        if not restored:
            # Simple mini-batch training
            n = train_images.shape[0]
            for i in range(steps):
                idx = np.random.randint(0, n, size=batch_size)
                feed = {
                    x: train_images[idx],
                    y_true: train_labels[idx],
                    keep_prob: 0.5
                }
                sess.run(train_step, feed_dict=feed)

                if i % 100 == 0:
                    acc = sess.run(accuracy, feed_dict={
                        x: test_images[:2000],
                        y_true: test_labels[:2000],
                        keep_prob: 1.0
                    })
                    print("Step {} | Test Accuracy: {:.4f}".format(i, acc))

            saver.save(sess, MODEL_CKPT)
            print("Model saved to:", MODEL_CKPT)

        # Predict provided image
        # Ensure same scaling as training
        n_img = np.array(n_image, dtype=np.float32).reshape(1, -1)
        # If training used MinMaxScaler fitted to training set,
        # we should transform the input with that scaler:
        # Fit again on full training images (already fitted above)
        n_img_scaled = scaler.transform(n_img)

        pred_idx = sess.run(tf.argmax(y_pred, 1), feed_dict={
            x: n_img_scaled,
            y_true: np.zeros((1, NUM_CLASSES), dtype=np.float32),  # dummy
            keep_prob: 1.0
        })[0]

    # For balanced split, labels are indices; mapping to characters is dataset-specific.
    # Here we return the class index directly.
    s = "The predicted class index is ({})".format(pred_idx)
    return s, pred_idx

# ====== TKINTER UI ======
if __name__ == "__main__":
    st = ""

    root = Tk()
    root.geometry("500x200")
    root.winfo_toplevel().title("Handwritten Character Recognition")

    label1 = Label(root, text="Enter the image file path:")
    E1 = Entry(root, bd=5, width=50)

    def getVal():
        nonlocal_st = E1.get()
        # Use a closure-friendly approach to set outer 'st'
        global st
        st = nonlocal_st
        root.destroy()

    submit = Button(root, text="Submit", command=getVal)

    label1.pack(pady=10)
    E1.pack(pady=5)
    submit.pack(side=BOTTOM, pady=10)

    mainloop()

    # Preprocess and predict
    n_image, image, convo_image = input_emnist(st)  # flattened 784 vector, original, 28x28 image
    res, cpy = model_predict(n_image)

    # copy result to clipboard
    try:
        pyperclip.copy(str(cpy))
    except Exception:
        pass

    # Result window
    root2 = Tk()
    root2.winfo_toplevel().title("Handwritten Character Recognition - Result")
    root2.geometry("500x200")

    label2 = Label(root2, text=res)
    label2.config(font=("Courier", 20))
    label2.pack(pady=40)

    mainloop()
