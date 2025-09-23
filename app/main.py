import multiprocessing
import tempfile , time
import os,shutil
from fastapi import FastAPI, Request, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from functools import partial
# from pydub import AudioSegment
import librosa

# Custom Imports
from .src.CCGemini import AudioAnalyticsController,configparser
from .src.Helper import Helper
from .src.logger import InfoLogger,ErrorLogger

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

config = configparser.ConfigParser()
config.read("config.ini")


@app.post("/api/transcribe", tags=["Transcription Generation"])
async def audio_transcription(request: Request, audio: UploadFile = File(...)):
    '''Checks the uploaded audio for Sentiment and Emotion.'''
    infoLogger = InfoLogger(__name__)
    errorLogger = ErrorLogger("error")
    client_ip = request.client.host if request.client else "unknown"
    infoLogger.log(f"Received audio upload from IP: {client_ip}")

    detect = AudioAnalyticsController()
    helper = Helper()

    try:
        temp_dir = config.get("PATH", "temp_dir")
        os.makedirs(temp_dir, exist_ok=True)
        temp_chunk_file = config.get("PATH", "temp_chunk_file") 
        os.makedirs(temp_chunk_file, exist_ok=True)
        temp_json_file = config.get("PATH", "temp_json_file")
        os.makedirs(temp_json_file, exist_ok=True)
        prompt = (
            "You are an expert audio analyst. Your task is to transcribe the following audio "
            "and perform speaker diarization, sentiment analysis, and emotion analysis for each speaker's turn. "
            "Return the result as a single JSON object with a list of entries, where each entry represents a speaker's turn. "
            "Each JSON entry must have the following keys: "
            "**Name Identification**: If a speaker states their name (e.g., 'My name is Priya'), replace their generic label (like 'Customer') with their actual name for all their subsequent dialogue segments."
            "All conversation should be translated to English accurately and add them in translated_transcription key. "
            "Identify which speaker is the **Agent (company representative)** and which one is the **Customer**."
            "'start_time', 'end_time', 'speaker', 'transcription', 'sentiment_label', 'sentiment_score', 'emotion_label', 'translated_transcription'. "
            "For sentiment, use labels: 'positive', 'negative', or 'neutral'. "
            "For emotion, use labels: 'joy', 'anger', 'sadness', 'surprise', 'fear', 'neutral'."
        )

        # Save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=True, dir=temp_dir, suffix=os.path.splitext(audio.filename)[1]) as tmp:
            
            original_name=audio.filename
            details = await audio.read()
            tmp_path = tmp.name
            tmp.write(details)
            if tmp_path.endswith(".mp4"):
                tmp_path = helper.video_to_audio(tmp_path)

            # audio_info = AudioSegment.from_file(tmp_path)
            y, sr = librosa.load(tmp_path, sr=None)
            num_samples = len(y)             # total samples
            audio_duration_in_sec = num_samples / sr
            audio_info=(y,sr)

            if audio_duration_in_sec < 15 * 60:
                try: 
                    audio_data = detect.read_audio(tmp_path)
                    all_results = detect.analyze_audio(audio_data, prompt)
                    infoLogger.log(f"Audio analysis successful")
                except Exception as e:
                    errorLogger.log(f"Error during audio analysis: {e}")
                    return JSONResponse(content={"error": str(e)}, status_code=500)
            else:
                # Split audio into chunks and analyze each chunk in parallel
                num_procs = multiprocessing.cpu_count()-2
                start=time.time()
                # chunks_names = helper.slice_and_save_audio_at_least_min_length(audio_info)
                chunks_names=helper.slice_and_save_audio_librosa(audio_info,)
                print(time.time()-start,"seconds to split audio")
                all_results = []
                start=time.time()
                with multiprocessing.Pool(processes=num_procs) as pool:
                    func = partial(detect.multiple_process_analyse_audio, prompt=prompt)
                    all_results = pool.map(func, chunks_names)
                # print(all_results)
                all_results=helper.format_results(all_results)
                print("Time taken for chunked processing:", time.time()-start)
                infoLogger.log(f"Chunked audio analysis successful, total segments: {len(all_results)}")
            helper.save_results(all_results, os.path.join(temp_json_file,f"{os.path.splitext(os.path.basename(original_name))[0]}_final.json" ))


    except Exception as e:
        errorLogger.log(f"Error processing uploaded audio: {e}")
        all_results={"error": str(e)}
    finally:
        shutil.rmtree(temp_chunk_file, ignore_errors=True)
        # shutil.rmtree(temp_json_file, ignore_errors=True)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return JSONResponse(content=all_results)

@app.post("/api/analyse-transcription", tags=["Transcription Analysis"])
async def analyse_transcription(request: Request, transciption: UploadFile = File(...)):
    
    pass