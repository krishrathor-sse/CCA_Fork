from fastapi import FastAPI, HTTPException, Request, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import os
import json
from pydub import AudioSegment

# Custom Imports
from .CCGemini import AudioAnalyticsController,configparser
from .logger import InfoLogger,ErrorLogger

app = FastAPI(title="Audio Analysis")

# Define allowed origins (here: all origins allowed)
origins = ["*"]
# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,        # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],          # Allows all HTTP methods
    allow_headers=["*"],          # Allows all headers
)

@app.post("/analyse-audio", tags=["Audio Analysis"])
async def check_audio(request: Request, audio: UploadFile = File(...)):
    '''Checks the uploaded audio for Sentiment and Emotion.'''
    infoLogger = InfoLogger(__name__)
    errorLogger = ErrorLogger(__name__)
    client_ip = request.client.host if request.client else "unknown"
    infoLogger.log(f"Received audio upload from IP: {client_ip}")

    detect = AudioAnalyticsController()

    try:
        config = configparser.ConfigParser()
        config.read("config.ini")
        temp_dir = config.get("PATH", "temp_dir")
        os.makedirs(temp_dir, exist_ok=True)
        prompt = (
            "You are an expert audio analyst. Your task is to transcribe the following audio "
            "and perform speaker diarization, sentiment analysis, and emotion analysis for each speaker's turn. "
            "Return the result as a single JSON object with a list of entries, where each entry represents a speaker's turn. "
            "Each JSON entry must have the following keys: "
            "'start_time', 'end_time', 'speaker', 'transcription', 'sentiment_label', 'sentiment_score', 'emotion_label'. "
            "For sentiment, use labels: 'positive', 'negative', or 'neutral'. "
            "For emotion, use labels: 'joy', 'anger', 'sadness', 'surprise', 'fear', 'neutral'."
        )
        # Save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=True, dir=temp_dir, suffix=os.path.splitext(audio.filename)[1]) as tmp:

            details = await audio.read()
            tmp_path = tmp.name
            tmp.write(details)

            audio_info = AudioSegment.from_file(tmp_path)

            if audio_info.duration_seconds < 15 * 60:
                try: 
                    audio_data = detect.read_audio(tmp_path)
                    all_results = detect.analyze_audio(audio_data, prompt)
                    infoLogger.log(f"Audio analysis successful")
                except Exception as e:
                    errorLogger.log(f"Error during audio analysis: {e}")
                    return JSONResponse(content={"error": str(e)}, status_code=500)
            else:
                pass

    except Exception as e:
        errorLogger.log(f"Error processing uploaded audio: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)
    

    return JSONResponse(content=all_results)

