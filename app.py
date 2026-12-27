import json
import numpy as np
import tensorflow as tf
import gradio as gr

model = tf.keras.models.load_model('dog_model.keras', compile=False)
names = json.load(open('class_names.json'))

def predict(image):
    if image is None:
        return {}
    x = tf.image.resize_with_pad(np.array(image.convert('RGB')), 224, 224)
    p = model.predict(x[None], verbose=0)[0]
    return {names[i].replace('_', ' '): float(p[i]) for i in p.argsort()[::-1][:5]}

gr.Interface(
    fn=predict,
    inputs=gr.Image(type='pil', label='Dog photo'),
    outputs=gr.Label(label='Top 5 breeds'),
    title='Dog Breed Classifier',
    description='ConvNeXtTiny, 120 breeds. It will name a breed even for a non-dog photo.'
).launch()
