# Project guide: what it does and how
This project is a small machine-learning web app for screening diabetic retinopathy from
retinal/fundus photos.

## In one sentence

The app takes a photo of the back of the eye (a fundus photo) and uses a trained convolutional
neural network (CNN) to classify how severe the diabetic retinopathy is, on a scale of five stages.

## Why this matters

Diabetic retinopathy is damage to the retina's tiny blood vessels caused by long-term high blood sugar.
It often has no symptoms until it is advanced, and it is a leading cause of preventable blindness.
Screening photos are normally graded by specialists, so automatic grading can help where there are few of them.

## The five outputs

| Index | Stage | Meaning |
|---|---|---|
| 0 | No DR | Nothing found |
| 1 | Mild | Tiny swellings in vessels (microaneurysms) |
| 2 | Moderate | More vessels affected, possible leaks |
| 3 | Severe | Many blocked vessels, high risk of progression |
| 4 | Proliferative | New fragile vessels, risk of serious vision loss |

## What happens when you click "Analyze image"

1. **Browser (static/js/app.js)** sends the image to `POST /api/predict/` using `fetch`, with Django's CSRF token.
2. **View (views.py, `predict`)** checks the file (is it an image, is it under 10 MB) and passes it on.
3. **Prediction (process.py, `predict`)**
   - converts the image to RGB and crops/resizes it to 224 x 224 pixels (the size the model was trained on),
   - scales pixel values from 0..255 to about -1..1,
   - runs the CNN, which returns 5 probabilities that add up to 100%,
   - takes the largest as the predicted stage; its value is the *confidence*.
4. **Database (models.py)** stores the result so it appears on the History page.
5. **Browser** draws the stage, the severity scale and the five probability bars from the JSON reply.

## What changed from the original project

| Original | Now |
|---|---|
| Only the file *name* was sent, so only images in the `test` folder worked | Real image upload, with validation |
| Model reloaded on every request | Model loaded once and reused |
| One shared `graph.png` overwritten by every request | Chart drawn in the browser, nothing shared |
| Result read inside the AJAX *error* handler | Normal JSON response and proper error messages |
| Hard-coded path from the author's laptop | Relative paths |
| Empty database | History of results |
| Needed internet for CSS, fonts and images | Fully offline |
| "Accuracy" label (really the confidence) | Labelled "confidence" |
| No warnings | Warnings for low confidence and non-retina images |

## The model

`keras_model.h5` is a CNN with a MobileNet-style backbone, exported in the Google Teachable Machine format.
Input: 224 x 224 x 3. Output: 5 probabilities. It is loaded with the `tf_keras` package because it was saved
with an older Keras version than the one installed with current TensorFlow.

The training data, training process and measured accuracy are **not in the code**. They are in the project
report (link in the README). Read it before your presentation and note the accuracy figure.

## Likely viva questions

**What is a CNN and why use one for images?**
A CNN slides small filters over the image to detect edges, then textures, then larger patterns such as
vessel damage. It shares the same filters across the whole image, so it needs far fewer parameters than a
fully connected network and finds patterns wherever they appear.

**Why resize to 224 x 224?**
The network has a fixed input size, set when it was trained. Every image must match it.

**What does the confidence number mean?**
The probability the model gives to its chosen stage. It is not the overall accuracy of the model. A model can
be confidently wrong.

**What is transfer learning?**
Starting from a network already trained on a large general dataset (here, a MobileNet-style one) and
retraining the last layers on retina images. It needs much less data and training time.

**What are the limits of the project?**
It was trained on one dataset, so other cameras or poor image quality can reduce accuracy. It only handles
diabetic retinopathy. It is not clinically validated. The confidence value is not a guarantee.

**How would you improve it?**
Train on a larger, more varied dataset; evaluate with a confusion matrix and per-class sensitivity and
specificity; add visual explanations such as Grad-CAM heatmaps; handle image quality checks properly;
deploy with a production server and user accounts.

**Why is sensitivity important in medical screening?**
Missing a sick patient (false negative) is usually worse than a false alarm, so screening systems aim for high
sensitivity, even at the cost of some extra referrals.

**Why Django?**
It provides routing, templates, database access (ORM), CSRF protection and an admin site out of the box, and
it is Python, the same language as the ML code.
