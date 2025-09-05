from fastapi import FastAPI, HTTPException, Request, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tempfile
import os
import json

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
        # Save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=True, dir=temp_dir, suffix=os.path.splitext(audio.filename)[1]) as tmp:
            details = await audio.read()
            tmp_path = tmp.name
            tmp.write(details)
        infoLogger.log(f"Temporary audio file created at: {tmp_path}")
        audio_data = detect.read_audio(tmp_path)
    
    except Exception as e:
        errorLogger.log(f"Error processing uploaded audio: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

    prompt = (
        "You are an expert audio analyst. Your task is to transcribe the following audio "
        "and perform speaker diarization, sentiment analysis, and emotion analysis for each speaker's turn. "
        "Return the result as a single JSON object with a list of entries, where each entry represents a speaker's turn. "
        "Each JSON entry must have the following keys: "
        "'start_time', 'end_time', 'speaker', 'transcription', 'sentiment_label', 'sentiment_score', 'emotion_label'. "
        "For sentiment, use labels: 'positive', 'negative', or 'neutral'. "
        "For emotion, use labels: 'joy', 'anger', 'sadness', 'surprise', 'fear', 'neutral'."
    )
    try: 
        all_results = detect.analyze_audio(audio_data, prompt)
        infoLogger.log(f"Audio analysis successful")
    except Exception as e:
        errorLogger.log(f"Error during audio analysis: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

    return JSONResponse(content=all_results)


# @app.post("/analyze-audio/")
# async def analyze_audio(file: UploadFile = File(...)):
#     # Save uploaded file to a temporary location
#     with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as tmp:
#         tmp.write(await file.read())
#         tmp_path = tmp.name
#     try:
#         # Upload audio to Gemini
#         audio_file = genai.upload_file(path=tmp_path)
#         prompt = (
#             "You are an expert audio analyst. Your task is to transcribe the following audio "
#             "and perform speaker diarization, sentiment analysis, and emotion analysis for each speaker's turn. "
#             "Return the result as a single JSON object with a list of entries, where each entry represents a speaker's turn. "
#             "Each JSON entry must have the following keys: "
#             "'start_time', 'end_time', 'speaker', 'transcription', 'sentiment_label', 'sentiment_score', 'emotion_label'. "
#             "For sentiment, use labels: 'positive', 'negative', or 'neutral'. "
#             "For emotion, use labels: 'joy', 'anger', 'sadness', 'surprise', 'fear', 'neutral'."
#         )
#         model = genai.GenerativeModel("gemini-2.5-flash")
#         response = model.generate_content([prompt, audio_file])
#         json_response = response.text.strip("`json").strip("`").strip()
#         result = json.loads(json_response)
#         return JSONResponse(content=result)
#     except Exception as e:
#         return JSONResponse(content={"error": str(e)}, status_code=500)
#     finally:
#         os.remove(tmp_path)