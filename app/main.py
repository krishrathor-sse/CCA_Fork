import multiprocessing
import tempfile , time
import os,shutil
import json,yaml
from bson import json_util
import librosa
import asyncio,io
from fastapi import FastAPI, HTTPException, Request, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from functools import partial
from pathlib import Path
from pydantic import BaseModel
from datetime import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv


# Custom Imports
from .src.CCGemini import AudioAnalyticsController,configparser,AudioAgentController
from .src.Helper import Helper
from .src.logger import InfoLogger,ErrorLogger
from .src.mongoUtil import MongoUtil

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
load_dotenv()


# --- Pydantic Models for request bodies ---
class QuestionRequest(BaseModel):
    transcript_text: str
    question: str


@app.get("/")
def read_root():
    return {"status": "Call Analytics API is running."}


@app.get("/api/sop")
def get_sop():
    """Endpoint to read and return the current SOP YAML file."""
    try:
        sop_file = config.get("FILE", "sop_file")
        with open(sop_file, 'r') as f:
            sop_data = yaml.safe_load(f)
        return sop_data
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="SOP file not found.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/transcribe", tags=["Transcription Generation"])
async def audio_transcription(request: Request, audio: UploadFile = File(...)):
    '''Transcribes the audio file and returns the transcription along with metadata.'''
    infoLogger = InfoLogger(__name__)
    errorLogger = ErrorLogger("error")
    client_ip = request.client.host if request.client else "unknown"
    infoLogger.log(f"Received audio upload from IP: {client_ip}")
    collection_name = os.getenv("MONGO_METADATA_COLLECTION")

    detect = AudioAnalyticsController()
    helper = Helper()
    db_util = MongoUtil()

    try:
        current_time=datetime.now(ZoneInfo("UTC")).strftime("%d/%m/%y %H:%M:%S")
        current_time2=datetime.now(ZoneInfo("UTC")).isoformat()
        temp_dir = config.get("PATH", "temp_dir")
        os.makedirs(temp_dir, exist_ok=True)
        temp_chunk_file = config.get("PATH", "temp_chunk_file") 
        os.makedirs(temp_chunk_file, exist_ok=True)
        temp_json_file = config.get("PATH", "temp_json_file")
        os.makedirs(temp_json_file, exist_ok=True)
        prompt_file = config.get("FILE", "prompt_file")
        with open(prompt_file, 'r') as f:
            prompts = yaml.safe_load(f)
        prompt = (
            prompts['transcript_prompt']
        )

        # Save uploaded file to a temporary location
        with tempfile.NamedTemporaryFile(delete=True, dir=temp_dir, suffix=os.path.splitext(audio.filename)[1]) as tmp:
            
            original_name=audio.filename
            details = await audio.read()

            tmp_path = tmp.name
            tmp.write(details)

            if tmp_path.endswith(".mp4"):
                tmp_path = helper.video_to_audio(tmp_path)

            if tmp_path.endswith(".m4a"):
                tmp_path = helper.m4a_to_wav(tmp_path)
            print("Temporary audio path:", tmp_path)
            # audio_info = AudioSegment.from_file(tmp_path)
            y, sr = librosa.load(tmp_path, sr=None)
            num_samples = len(y)             # total samples
            audio_duration_in_sec = num_samples / sr
            audio_info=(y,sr)

            if audio_duration_in_sec < 15 * 60:
                try: 
                    audio_data = detect.read_audio(tmp_path)
                    all_results,meta_data = detect.analyze_audio(audio_data, prompt)
                    all_results={"transcription": all_results}
                    infoLogger.log(f"Audio analysis successful")
                except Exception as e:
                    errorLogger.log(f"Error during audio analysis: {e}")
                    return JSONResponse(content={"error": str(e)}, status_code=500)
            else:
                # Split audio into chunks and analyze each chunk in parallel
                num_procs = multiprocessing.cpu_count()-2
                start=time.time()
                # chunks_names = helper.slice_and_save_audio_at_least_min_length(audio_info)
                chunks_list=helper.slice_and_save_audio_librosa(audio_info)
                print(time.time()-start,"seconds to split audio")
                chunks_names=[chunk[0] for chunk in chunks_list]
                all_results = []
                start=time.time()
                with multiprocessing.Pool(processes=num_procs) as pool:
                    func = partial(detect.multiple_process_analyse_audio, prompt=prompt)
                    results = pool.map(func, chunks_names)
                all_results,meta_data=zip(*results)
                # print(all_results)
                # with open(f"temp/{os.path.splitext(os.path.basename(original_name))[0]}_debug.json", "w", encoding="utf-8") as f:
                #     json.dump(all_results, f, ensure_ascii=False, indent=2)
                # print(meta_data)
                meta_data=list(meta_data)
                all_results=list(all_results)
                all_results=helper.format_results(all_results)
                all_results={"transcription": all_results}
                print("Time taken for chunked processing:", time.time()-start)
                infoLogger.log(f"Chunked audio analysis successful, total segments: {len(all_results)}")
            if isinstance(meta_data, dict):
                #Insert to mongo
                meta_data.update({"audio_duration": audio_duration_in_sec, "audio_filename": original_name, "processed_at": current_time,
                                  "UTC_Timestamp": current_time2,
                                  "num_chunks": len(chunks_names) if audio_duration_in_sec >= 15 * 60 else 1

                                  })
                final_meta_data=meta_data
            elif isinstance(meta_data, list):
                temp_meta={}
                for meta in meta_data:
                    temp_meta.update(meta)
                meta_data=temp_meta
                for item in chunks_list:
                    if item[0] in list(meta.keys()):
                        meta[item[0]]["chunk_duration"] = item[1]

                final_meta_data = {
                    "audio_duration": audio_duration_in_sec,
                    "audio_filename": original_name,
                    "processed_at": current_time,
                    "UTC_Timestamp": current_time2,
                    "num_chunks": len(chunks_names) if audio_duration_in_sec >= 15 * 60 else 1,
                    "chunks_metadata": meta_data
                }
                final_meta_data=helper.calculate_and_update_tokens(final_meta_data)
                # with open(os.path.join(temp_json_file, "full_metadata.json"), 'w') as f:
                #     json.dump(final_meta_data, f)
            new_doc = [dict(final_meta_data)]
            db_util.insert_documents(new_doc, collection_name)
            all_results.update({"audio_duration": audio_duration_in_sec, "audio_filename": original_name, "processed_at": current_time, "UTC_Timestamp": current_time2})
            helper.save_results(all_results, os.path.join(temp_json_file, f"{os.path.splitext(os.path.basename(original_name))[0]}_final.json"))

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
async def analyse_transcription(request: Request, transcription: UploadFile = File(...)):
    '''Analyzes the provided transcription for Script Adherence, Lead Scoring, and answers specific questions.'''
    infoLogger = InfoLogger(__name__)
    errorLogger = ErrorLogger("error")
    client_ip = request.client.host if request.client else "unknown"
    infoLogger.log(f"Received transcription analysis request from IP: {client_ip}")
    collection_name = os.getenv("MONGO_METADATA_COLLECTION")
    analyse = AudioAgentController()
    helper = Helper()
    db_util = MongoUtil()

    try:
        current_time=datetime.now(ZoneInfo("UTC")).strftime("%d/%m/%y %H:%M:%S")
        current_time_UTC=datetime.now(ZoneInfo("UTC")).isoformat()
        temp_dir = config.get("PATH", "temp_dir")
        os.makedirs(temp_dir, exist_ok=True)
        temp_json_file = config.get("PATH", "temp_json_file")
        os.makedirs(temp_json_file, exist_ok=True)
        questionnaire_file = config.get("FILE", "questionans_file")
        persona_questionnaire_file = config.get("FILE", "persona_questionnaire_file")
        sop_scheduling_file = config.get("FILE", "sop_scheduling_file")
        sop_file=config.get("FILE", "sop_file")

        try:
            # print(os.getcwd(),sop_scheduling_file,questionnaire_file)
            sop_points=helper.load_sop_scheduling_yaml(sop_scheduling_file)
            questionnaire=helper.parse_questionnaire_yaml(questionnaire_file)
            persona_guidelines = helper.parse_questionnaire_yaml(persona_questionnaire_file)
            sop_points_2=helper.load_sop_yaml(sop_file)

        except Exception as e:
            errorLogger.log(f"Error loading SOP or questionnaire files: {e}")
            return JSONResponse(content={"error": "Failed to load SOP or questionnaire files."}, status_code=500)
        # 3. Run the full pipeline
        content = await transcription.read()
        text = content.decode("utf-8")
        transcript_data = json.loads(text)
        # Step 2: Run enrichment agents in parallel
        enrichment_tasks_names = ["Persona Analysis", "SOP Adherence", "Lead Scoring"]
        transcript=Helper.transition_to_conversion(transcript_data['transcription'])
        start=time.time()
        enrichment_tasks = [
            analyse.agent_02a_persona_analyzer(transcript, persona_guidelines),
            analyse.agent_02b_sop_adherence(transcript, sop_points),
            analyse.agent_02c_lead_scoring(transcript, questionnaire)
        ]
        enrichment_results = await asyncio.gather(*enrichment_tasks)
        print("Time taken for enrichment tasks:", time.time()-start)
        meta_data={}
        # Step 3: Aggregate results
        final_call_record={'transcription':transcript_data['transcription'],'audio_duration':transcript_data.get('audio_duration','N/A'), 
                           "audio_filename": transcript_data.get('audio_filename','N/A'), "processed_at": transcript_data.get('processed_at',current_time), "UTC_Timestamp": transcript_data.get('UTC_Timestamp',current_time_UTC) }
        for index, result_tuple in enumerate(enrichment_results):
            result, meta_data1 = result_tuple
            meta_data.update(meta_data1)
            final_call_record.update(result)

        #Update mongo document based on audio filename
        if "audio_filename" in final_call_record and final_call_record["audio_filename"]!="N/A":
            query = {"audio_filename": final_call_record["audio_filename"]}
            update = {"$set": meta_data}
            update_operation = [{"filter": query, "update": update}]

            # Correctly call the method with the list of operations
            db_util.update_documents(updates=update_operation, collection_name=collection_name)
        with open(os.path.join(temp_json_file, (Path(transcription.filename).stem + f"_analysis.json")), 'w') as f:
            json.dump(final_call_record, f)

        return JSONResponse(content=final_call_record)

    except Exception as e:
        errorLogger.log(f"Error during transcription analysis: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred during processing: {e}")
    
@app.post("/api/full-analysis", tags=["Full Audio Analysis"])
async def full_audio_analysis(request: Request, audio: UploadFile = File(...)):
    '''Performs full analysis: Transcription, Sentiment, Emotion, Script Adherence, Lead Scoring, and answers specific questions.'''
    infoLogger = InfoLogger(__name__)
    errorLogger = ErrorLogger("error")
    client_ip = request.client.host if request.client else "unknown"
    infoLogger.log(f"Received full audio analysis request from IP: {client_ip}")
    try:
        # Step 1: Transcribe the audio and get initial analysis
        current_time=datetime.now(ZoneInfo("UTC")).strftime("%d/%m/%y %H:%M:%S")

        transcription_response = await audio_transcription(request, audio)
        transcription_data = json.loads(transcription_response.body.decode("utf-8"))
        if "error" in transcription_data:
            print("Error in transcription:", transcription_data["error"])
        # if "error" in transcription_response.body.decode("utf-8"):
            
            return transcription_response  # Return error if transcription failed
        else:
            transcription_data = json.loads(transcription_response.body.decode("utf-8"))
            buffer = io.BytesIO(json.dumps(transcription_data).encode("utf-8"))
            transcription_file = UploadFile(
                filename=f"{Path(audio.filename).stem}_transcription.json",
                file=buffer
            )
            final_analysis_response = await analyse_transcription(request, transcription_file)
            infoLogger.log("Final analysis completed successfully.")
            db_util = MongoUtil()
            json_bytes = final_analysis_response.body.decode("utf-8")
            # 3. Decode the bytes to a string
            # json_string = json_bytes.decode('utf-8')
            # # 4. Parse the JSON string back into a dictionary
            my_dict = json.loads(json_bytes)
            new_doc = [my_dict]
            db_util.insert_documents(new_doc)
            return_json=json.loads(json_util.dumps(my_dict))
            return JSONResponse(content=return_json)
    except Exception as e:
        errorLogger.log(f"Error during full audio analysis: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred during processing: {e}")
    

@app.get("/api/questionnaire") # <-- NEW ENDPOINT
def get_questionnaire():
    """Endpoint to read and return the current Questionnaire YAML file."""
    try:
        infoLogger = InfoLogger(__name__)
        errorLogger = ErrorLogger("error")
        QUESTIONNAIRE_PATH= config.get("FILE", "questionans_file")

        with open(QUESTIONNAIRE_PATH, 'r') as f:
            questionnaire_data = yaml.safe_load(f)
        infoLogger.log("Questionnaire file read successfully.")
        return questionnaire_data
    except FileNotFoundError:
        errorLogger.log("Questionnaire file not found.")
        raise HTTPException(status_code=404, detail="Questionnaire file not found.")
    except Exception as e:
        errorLogger.log(f"Error reading questionnaire file: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ask-question") # <-- NEW ENDPOINT
async def ask_question(request: QuestionRequest):
    """Endpoint to answer a specific question based on a transcript."""
    infoLogger = InfoLogger(__name__)
    errorLogger = ErrorLogger("error")
    try:
        answer_agent= AudioAgentController()
        result = await answer_agent.agent_rag_question_answerer(request.transcript_text, request.question)
        infoLogger.log("Question answered successfully.")
        return result
    except Exception as e:
        errorLogger.log(f"Error answering question: {e}")
        raise HTTPException(status_code=500, detail=f"Error answering question: {e}")
