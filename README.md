# Dog Breed Classifier (120 breeds)
Transfer learning on 20,580 dog images, with a Gradio app.

![App](app_screenshot.png.png)

## Model comparison (validation, frozen backbone)
| Model | Top-1 | Top-5 |
|---|---|---|
| ConvNeXtTiny | 89.73% | 99.32% |
| EfficientNetV2S | 88.27% | 99.06% |
| EfficientNetB0 | 83.54% | 98.22% |
| MobileNetV2 | 78.65% | 96.63% |

## Final result (test set, fine-tuned ConvNeXtTiny)
89.67% top-1, 99.29% top-5, 0.894 macro F1.

## Error analysis
![Grad-CAM](gradcam_errors.png)

## Baseline training curves (EfficientNetB0)
![Curves](training_curves.png)

## Run the app
Download `dog_model.keras` from Releases into this folder, then:

    pip install -r requirements.txt
    python app.py

## Limitations
ImageNet pretraining overlaps with this dataset, so scores are likely optimistic.
The model always answers with one of 120 classes, even for non-dog photos.
