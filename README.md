# Voice-to-Voice Translator

A Streamlit application that translates audio from English to various languages using OpenAI's Whisper for speech recognition, GPT for translation, and Google Text-to-Speech (gTTS) for speech synthesis.

## Features

- Upload WAV or MP3 audio files in English
- Support for multiple target languages (Hindi, French, Spanish, German, Italian, Japanese)
- Real-time transcription and translation
- Audio playback of translated text
- Simple and intuitive user interface

## Setup Instructions

1. Clone this repository:
```bash
git clone <repository-url>
cd voice_translator
```

2. Create a virtual environment and activate it:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On Unix or MacOS
source venv/bin/activate
```

3. Install the required packages:
```bash
pip install -r requirements.txt
```

4. Set up your OpenAI API key:
Create a `.env` file in the project root and add your OpenAI API key:
```
OPENAI_API_KEY=your-api-key-here
```

5. Run the application:
```bash
streamlit run app.py
```

## Requirements

See `requirements.txt` for a full list of dependencies. Key packages include:
- streamlit
- openai
- whisper
- gTTS
- python-dotenv
- soundfile

## Usage

1. Launch the application using `streamlit run app.py`
2. Upload an English audio file (WAV or MP3 format)
3. Select your target language from the dropdown menu
4. Click "Translate" to process the audio
5. View the original and translated text
6. Play or download the translated audio

## Error Handling

The application includes error handling for:
- Invalid or empty audio files
- Unsupported file formats
- Transcription errors
- Translation errors
- Text-to-speech conversion errors

## Sample Input/Output

- Input: English audio file saying "Hello, how are you?"
- Selected Language: Hindi
- Output:
  - Original Text: "Hello, how are you?"
  - Translated Text: "नमस्ते, आप कैसे हैं?"
  - Audio Output: Hindi speech of the translated text

## License

MIT License

## Contributing

Feel free to open issues or submit pull requests for improvements.
