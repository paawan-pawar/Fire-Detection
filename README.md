# Fire Detection System

This project uses a webcam or video source to detect fire in real time. It highlights likely fire regions on the video feed and plays an alert sound when fire is detected.

The main implementation is in [model.py](model.py). It currently uses traditional image-processing rules based on fire-like colors and intensity variation, and it also includes a placeholder hook for a deep-learning model if you want to extend it later.

## Features

- Real-time fire detection from a webcam feed.
- Fire region highlighting with bounding boxes.
- Alert audio playback when fire is detected.
- Optional deep-learning mode stub for future model integration.
- Screenshot capture with the `s` key.

## Requirements

Install Python 3.10 or newer, then install these packages:

- `opencv-python`
- `numpy`
- `pygame`

Optional packages used by helper functions or future extensions:

- `gTTS`
- `pyttsx3`
- `torch`
- `torchvision`

## How To Run

1. Open PowerShell in the project folder.
2. Install dependencies:

```bash
pip install opencv-python numpy pygame
```

3. Make sure an audio file exists in the same folder as `model.py`.

The script looks for `AB_mkba.mp3` first. If it is not found, it tries to generate `custom_alert.mp3` with `gTTS`.

4. Run the program:

```bash
python model.py
```

If `python` does not work on your system, try `py model.py` instead.

If you want to use a virtual environment, create and activate it before installing the packages.

## Controls

- `q` quits the program.
- `t` toggles between traditional detection and the deep-learning placeholder.
- `s` saves a screenshot of the current processed frame.

## Notes

- By default, the app uses camera index `0`, which is usually the primary webcam.
- If your webcam is already in use or the camera index is different, update the `camera_index` argument in `model.py`.
- The deep-learning path is not fully implemented yet; it currently falls back to the traditional detector.
- If audio does not play, check that your MP3 file is valid and that `pygame` can access it.

## Example Audio Setup

If you want to create your own alert file, you can use the built-in helper in `model.py` or generate one manually with text-to-speech.

Example alert text:

```text
Warning! Fire detected! Please evacuate immediately!
```
