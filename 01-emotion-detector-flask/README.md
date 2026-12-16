# Final project: Emotion Detector

This is the **Final project** for the IBM Generative AI Engineering / Developing AI Applications with Python and Flask course.

## Overview

The Emotion Detector web application analyzes text input using the Watson NLP EmotionPredict service (or compatible emotion detection backend) and returns scores for five emotions (`anger`, `disgust`, `fear`, `joy`, `sadness`) along with the `dominant_emotion`.

## Project Structure

- `EmotionDetection/emotion_detection.py`: Core `emotion_detector` function calling the Watson NLP EmotionPredict endpoint and formatting the response dictionary.
- `EmotionDetection/__init__.py`: Package initialization exposing `emotion_detector`.
- `test_emotion_detection.py`: Unit tests covering `joy`, `anger`, `disgust`, `sadness`, and `fear`.
- `server.py`: Flask web server providing `/` and `/emotionDetector` routes with error handling for blank/invalid input.
- `templates/index.html`: Frontend HTML interface.
- `static/mywebscript.js`: Frontend JavaScript calling `/emotionDetector`.
