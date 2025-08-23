# WhisperTiny Speech-To-Text for Unity

[![Unity Inference Engine](https://img.shields.io/badge/Unity_Inference_Engine-2.3.0-blue.svg?style=for-the-badge)](https://docs.unity3d.com/Packages/com.unity.ai.inference@2.2/manual/index.html)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow.svg?style=for-the-badge)](https://huggingface.co/unity/inference-engine-whisper-tiny/tree/main/models)

This project demonstrates the use of [WhisperTiny](https://arxiv.org/abs/2212.04356) models within the Unity AI Inference Engine for Speech to Text conversion.

Whisper is a model that was trained on labelled data for automatic speech recognition (ASR) and speech translation. 
Whisper was proposed in the paper [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) by Alec Radford et al from OpenAI.

![Demo Scene](Documentation/images/the-demo-scene.png "The demo scene")


## Key Features

- **Speech Input**: Perform local speech-to-text using neural inference
- **Multilingual Support**: Supports English, German, French voice input.

## Requirements

- **Unity**: `6000.1.11f1`
- **Inference Engine**: `2.3.0`

##  Models (ONNX)

You can download the WhisperTiny models from the `Unity` repository on Hugging Face.

| Model Name | Hugging Face Link |
| :--- | :--- |
| **decoder_model** | [`models/decoder_model.onnx`](https://huggingface.co/unity/inference-engine-whisper-tiny/blob/main/models/decoder_model.onnx) |
| **decoder_with_past_model** | [`models/decoder_with_past_model.onnx`](https://huggingface.co/unity/inference-engine-whisper-tiny/blob/main/models/decoder_with_past_model.onnx) |
| **encoder_model** | [`models/encoder_model.onnx`](https://huggingface.co/unity/inference-engine-whisper-tiny/blob/main/models/encoder_model.onnx) |
| **logmel_spectrogram** | [`models/logmel_spectrogram.onnx`](https://huggingface.co/unity/inference-engine-whisper-tiny/blob/main/models/logmel_spectrogram.onnx) |


**Vocab JSON**  [`data/vocab.json`](https://huggingface.co/unity/inference-engine-whisper-tiny/blob/main/data/vocab.json) 


## Getting Started

### Project Setup

1. Clone or download this repository.
2. Download the WhisperTiny ONNX models and the vocab.json file from the [`Unity Hugging Face repository`](https://huggingface.co/unity/inference-engine-whisper-tiny/tree/main) and place the contents into the `/Assets/Data` directory in your project.
3. Add the model assets to the **RunWhisper** component of the **MicrophoneManager** GameObject.

![Add the ONNX models](Documentation/images/adding-the-onnx-models.png "Add ONNX models")

### Run the Demo Scene

1. Open the `/Assets/Scenes/Runtime AI Sample Scene.unity` scene in the Unity Editor.
2. Run the scene to see test the Speech-To-Text conversion

Try yourself:

[![Try the demo](https://img.youtube.com/vi/31LuZegvZHw/0.jpg)](https://www.youtube.com/watch?v=31LuZegvZHw)

## How to Use

When the record button is pressed, the microphone activates and audio is captured into an AudioClip. Pressing the button again will stop the recording.

The recorded audio clip will be used for Speech recognition. The worklfow (simplified)

#### Step 1: Audio Preprocessing to convert audio into time-frequency representation (log-Mel spectrogram)

#### Step 2: Encoder processes the spectrogram to extract meaningful features from the audio

#### Step 3: Decoder takes the encoded features and generates text output. The decoder predicts one token (word/character) at a time.

The dropdown menu allows you to select the desired input language. Once processing is complete, the detected text will be displayed in the text field.

## License

This project depends on 3rd party neural networks. Please refer to the orignial [WhisperTiny](https://huggingface.co/openai/whisper-tiny) repositories for detailed license information.
