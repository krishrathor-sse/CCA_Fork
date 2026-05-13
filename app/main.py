import uuid
import yaml
import os, shutil
import tempfile
import json
from typing import Optional

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    File,
    UploadFile,
    Depends,
    BackgroundTasks,
    Form,
    status,
)
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import boto3
from botocore.exceptions import ClientError
from urllib.parse import urlparse
from datetime import datetime
from pathlib import Path

from app.core import config
from app.src.Helper import Helper
from app.src.logger import get_logger
from app.src.services import AudioProcessingService
from app.src.llm_service import LLMService
from app.src.email_service import EmailService, EmailServiceLocalSingleton # <-- Import EmailService

# --- App Initialization ---
app = FastAPI(debug=True)
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,  # Allow cookies to be included in cross-origin requests
    allow_methods=["*"],     # Allow all HTTP methods (GET, POST, PUT, DELETE, etc.)
    allow_headers=["*"],     # Allow all headers in the request
)

config.initialize_directories()
logger = get_logger(__name__)

# --- Pydantic Models ---
class QuestionRequest(BaseModel):
    transcript_text: str
    question: str

class ReprocessRequest(BaseModel):
    source_collection: str
    target_collection: str
    mapping_file_path: str

# Add this model with your existing Pydantic models
class SOPReanalysisRequest(BaseModel):
    collection_name: str
    call_id: Optional[str] = None  # If provided, only reanalyze this specific call
    limit: Optional[int] = None    # Limit number of documents to process

# --- Dependency Injection Providers ---
def get_audio_service():
    return AudioProcessingService()

def get_llm_service():
    return LLMService()

# New dependency provider for the EmailService
def get_email_service():
    return EmailService()

# --- API Endpoints ---
@app.on_event("startup")
async def startup_event():
    logger.info("Application startup...")

@app.get("/")
def read_root():
    return {"status": "Contact Center Analytics API is running."}

# --- NEW TEST ENDPOINT ---
@app.post(
    "/api/full-analysis",
    tags=["Production Endpoint"],
    status_code=status.HTTP_202_ACCEPTED,
)
async def full_audio_analysis(
    background_tasks: BackgroundTasks,
    request: Request,
    audio_file: UploadFile = File(None, description="The audio or video file to analyze."),
    s3_uri: str = Form(None, description="The link to the audio or video file to analyze."),
    lead_id: str = Form(..., description="The unique ID of the lead."),
    uploader_email: str = Form(..., description="Email address to send the final report to."),
    uploader_name: str = Form(..., description="Name of the person uploading the file."),
    sales_channel: str = Form(..., description="Sales channel - must be either 'IS' or 'FS'."),
    audio_service: AudioProcessingService = Depends(get_audio_service),
    
):
    """
    Accepts an audio file (either via upload or S3 URI) and metadata, 
    and schedules it for background processing.
    """
    client_ip = request.client.host if request.client else "unknown"
     # Validate sales_channel
    if sales_channel not in ["IS", "FS"]:
        raise HTTPException(
            status_code=400,
            detail="sales_channel must be either 'IS' or 'FS'"
        )

    if not audio_file and not s3_uri:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must provide either an audio file or an S3 URI."
        )

    if audio_file and s3_uri:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must provide either an audio file or an S3 URI, not both."
        )

    temp_file_path = None
    filename = None

    try:
        if s3_uri:
            print("Received S3 URI for processing.")
            filename = s3_uri.split("/")[-1]
            call_id = os.path.splitext(filename)[0]
            logger.info(
                f"Request accepted from IP: {client_ip} for S3 URI: {s3_uri}. Assigned Call ID: {call_id}, Sales Channel: {sales_channel}"
            )
            # Create a temporary file to store the downloaded audio
            with tempfile.NamedTemporaryFile(delete=False, dir=config.TEMP_DIR, suffix=f"-{filename}") as tmp:
                temp_file_path = tmp.name

                # Download the file from S3
                try:
                    s3_client = boto3.client("s3")
                    parsed_uri = urlparse(s3_uri)
                    bucket_name = parsed_uri.netloc
                    object_key = parsed_uri.path.lstrip('/')
                    
                    logger.info(f"Downloading s3://{bucket_name}/{object_key} to {temp_file_path}")
                    s3_client.download_file(bucket_name, object_key, temp_file_path)
                    if temp_file_path.endswith('.mp4'):
                        helper=Helper()
                        audio_path=helper.video_to_audio(temp_file_path)
                        os.remove(temp_file_path)
                        temp_file_path=audio_path
                except ClientError as e:
                    logger.error(f"Failed to download file from S3 URI '{s3_uri}': {e}", exc_info=True)
                    raise HTTPException(status_code=500, detail=f"Could not download file from S3: {e}")

        elif audio_file:
            print("Received audio file for processing.")
            filename = audio_file.filename
            call_id = str(uuid.uuid4())
            logger.info(
                f"Request accepted from IP: {client_ip} for file: {filename}. Assigned Call ID: {call_id}"
            )
            with tempfile.NamedTemporaryFile(delete=False, dir=config.TEMP_DIR, suffix=f"-{filename}") as tmp:
                shutil.copyfileobj(audio_file.file, tmp)
                temp_file_path = tmp.name
                if temp_file_path.endswith('.mp4'):
                    helper=Helper()
                    audio_path=helper.video_to_audio(temp_file_path)
                    os.remove(temp_file_path)
                    temp_file_path=audio_path

        logger.info(f"Saved input file to temporary path: {temp_file_path}")

    except Exception as e:
        # This will catch the HTTPException from the inner block and other potential errors
        if isinstance(e, HTTPException):
            raise e
        logger.error(f"Failed to prepare file for processing: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not save file for processing.")
    finally:
        if audio_file:
            await audio_file.close()

    background_tasks.add_task(
        audio_service.process_full_audio_analysis,
        temp_file_path=temp_file_path,
        original_filename=filename,
        call_id=call_id,
        lead_id=lead_id,
        uploader_email=uploader_email,
        uploader_name=uploader_name,
         sales_channel=sales_channel,
    )

    return {
        "message": "Your request has been accepted. The analysis will be processed in the background, and a notification will be sent to the provided email upon completion.",
        "call_id": call_id,
        "lead_id": lead_id,
        "sales_channel": sales_channel,
    }

@app.post("/api/ask-question", tags=["Production Q&A"])
async def ask_question(
    request: QuestionRequest, llm_service: LLMService = Depends(get_llm_service)
):
    logger.info(f"Received question: '{request.question[:50]}...'")
    try:
        answer = await llm_service.agent_rag_question_answerer(
            request.transcript_text, request.question
        )
        return JSONResponse(content=answer)
    except Exception as e:
        logger.error(f"Error answering question: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sop", tags=["Configuration"])
def get_sop():
    try:
        with open(config.SOP_FILE, "r") as f:
            sop_data = yaml.safe_load(f)
        return sop_data
    except Exception as e:
        logger.error(f"Error reading SOP file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/questionnaire", tags=["Configuration"])
def get_questionnaire():
    try:
        with open(config.QUESTIONNAIRE_FILE, "r") as f:
            questionnaire_data = yaml.safe_load(f)
        return questionnaire_data
    except Exception as e:
        logger.error(f"Error reading questionnaire file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reprocess-existing", tags=["Internal Reprocessing"])
async def reprocess_existing_documents(
        background_tasks: BackgroundTasks,
        request: ReprocessRequest,
        audio_service: AudioProcessingService = Depends(get_audio_service),
):
    """
    Reprocess existing documents from MongoDB collection.
    Reads documents, maps customer names to lead_ids, and runs full analysis.
    """
    logger.info(f"Starting reprocessing from collection: {request.source_collection}")

    try:
        # Validate that mapping file exists
        if not os.path.exists(request.mapping_file_path):
            raise HTTPException(
                status_code=400,
                detail=f"Mapping file not found: {request.mapping_file_path}"
            )

        # Schedule reprocessing in background
        background_tasks.add_task(
            audio_service.reprocess_existing_documents,
            source_collection=request.source_collection,
            target_collection=request.target_collection,
            mapping_file_path=request.mapping_file_path
        )

        return {
            "message": "Reprocessing started in background",
            "source_collection": request.source_collection,
            "target_collection": request.target_collection,
            "mapping_file": request.mapping_file_path
        }

    except Exception as e:
        logger.error(f"Error starting reprocessing: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reanalyze-sop", tags=["Internal Reprocessing"])
async def reanalyze_sop_adherence(
    background_tasks: BackgroundTasks,
    request: SOPReanalysisRequest,
    audio_service: AudioProcessingService = Depends(get_audio_service),
):
    """
    Rerun SOP adherence analysis on existing documents in MongoDB.
    Updates only the overall_pitch_score and sectional_pitch_scores fields.
    """
    logger.info(f"Starting SOP reanalysis for collection: {request.collection_name}")

    try:
        # Schedule reanalysis in background
        background_tasks.add_task(
            audio_service.reanalyze_sop_adherence,
            collection_name=request.collection_name,
            call_id=request.call_id,
            limit=request.limit
        )

        return {
            "message": "SOP reanalysis started in background",
            "collection_name": request.collection_name,
            "call_id": request.call_id or "all",
            "limit": request.limit or "no limit"
        }

    except Exception as e:
        logger.error(f"Error starting SOP reanalysis: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reanalyze-sop-sync", tags=["Internal Reprocessing"])
async def reanalyze_sop_adherence_sync(
    request: SOPReanalysisRequest,
    audio_service: AudioProcessingService = Depends(get_audio_service),
):
    """
    Synchronous version - rerun SOP adherence analysis and wait for completion.
    Use this for smaller datasets or when you need immediate results.
    """
    logger.info(f"Starting synchronous SOP reanalysis for collection: {request.collection_name}")

    try:
        result = await audio_service.reanalyze_sop_adherence(
            collection_name=request.collection_name,
            call_id=request.call_id,
            limit=request.limit
        )

        return result

    except Exception as e:
        logger.error(f"Error in synchronous SOP reanalysis: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reanalyze-reviewer-nudges", tags=["Internal Reprocessing"])
async def reanalyze_reviewer_nudges(
    background_tasks: BackgroundTasks,
    request: SOPReanalysisRequest,
    audio_service: AudioProcessingService = Depends(get_audio_service),
):
    """
    Recompute `reviewer_nudges_v1` on existing Mongo documents (transcript only).
    """
    logger.info(f"Starting reviewer nudges v1 reanalysis for collection: {request.collection_name}")
    try:
        background_tasks.add_task(
            audio_service.reanalyze_reviewer_nudges_v1,
            collection_name=request.collection_name,
            call_id=request.call_id,
            limit=request.limit,
        )
        return {
            "message": "Reviewer nudges v1 reanalysis started in background",
            "collection_name": request.collection_name,
            "call_id": request.call_id or "all",
            "limit": request.limit or "no limit",
        }
    except Exception as e:
        logger.error(f"Error starting reviewer nudges reanalysis: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reanalyze-reviewer-nudges-sync", tags=["Internal Reprocessing"])
async def reanalyze_reviewer_nudges_sync(
    request: SOPReanalysisRequest,
    audio_service: AudioProcessingService = Depends(get_audio_service),
):
    """Synchronous reviewer nudges v1 refresh."""
    logger.info(f"Synchronous reviewer nudges v1 for collection: {request.collection_name}")
    try:
        return await audio_service.reanalyze_reviewer_nudges_v1(
            collection_name=request.collection_name,
            call_id=request.call_id,
            limit=request.limit,
        )
    except Exception as e:
        logger.error(f"Error in synchronous reviewer nudges reanalysis: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post(
    "/api/full-analysis-file-only",
    tags=["Internal Testing"],
    status_code=status.HTTP_202_ACCEPTED,
)
async def full_audio_analysis_with_file(
        background_tasks: BackgroundTasks,
        request: Request,
        audio_file: UploadFile = File(..., description="The audio or video file to analyze."),
        lead_id: str = Form(..., description="The unique ID of the lead."),
        uploader_email: str = Form(..., description="Email address to send the final report to."),
        uploader_name: str = Form(..., description="Name of the person uploading the file."),
        sales_channel: str = Form(..., description="Sales channel - must be either 'IS' or 'FS'."),
        audio_service: AudioProcessingService = Depends(get_audio_service),
):
    """
    Accepts an audio file and metadata, and schedules it for background processing.
    """

    # Validate sales_channel
    if sales_channel not in ["IS", "FS"]:
        raise HTTPException(
            status_code=400,
            detail="sales_channel must be either 'IS' or 'FS'"
        )

    client_ip = request.client.host if request.client else "unknown"
    call_id = str(uuid.uuid4())
    logger.info(
        f"Request accepted from IP: {client_ip} for file: {audio_file.filename}. "
        f"Assigned Call ID: {call_id}, Sales Channel: {sales_channel}"
    )

    try:
        with tempfile.NamedTemporaryFile(delete=False, dir=config.TEMP_DIR, suffix=f"-{audio_file.filename}") as tmp:
            shutil.copyfileobj(audio_file.file, tmp)
            temp_file_path = tmp.name
            if temp_file_path.endswith('.mp4'):
                helper=Helper()
                audio_path=helper.video_to_audio(temp_file_path)
                os.remove(temp_file_path)
                temp_file_path=audio_path
        logger.info(f"Saved uploaded file to temporary path: {temp_file_path}")
    except Exception as e:
        logger.error(f"Failed to save uploaded file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Could not save uploaded file for processing.")
    finally:
        await audio_file.close()

    background_tasks.add_task(
        audio_service.process_full_audio_analysis,
        temp_file_path=temp_file_path,
        original_filename=audio_file.filename,
        call_id=call_id,
        lead_id=lead_id,
        uploader_email=uploader_email,
        uploader_name=uploader_name,
        sales_channel=sales_channel,  # Add this parameter
    )

    return {
        "message": "Your request has been accepted. The analysis will be processed in the background, and a notification will be sent to the provided email upon completion.",
        "call_id": call_id,
        "lead_id": lead_id,
        "sales_channel": sales_channel,
    }

@app.post("/api/test-email", tags=["Internal Testing"])
async def test_email_sending(
    recipient_email: str = Form(..., description="The email address to send the test email to."),
    email_service: EmailService = Depends(get_email_service)
):
    """
    A dedicated endpoint to test the email sending functionality in isolation.
    This does not run the full analysis pipeline.
    """
    logger.info(f"Received request to send a test email to: {recipient_email}")
    try:
        # Create a sample JSON payload to simulate a real analysis result
        sample_call_id = str(uuid.uuid4())
        sample_analysis_json = {
            "call_id": sample_call_id,
            "lead_id": "LEAD-TEST-123",
            "uploader_name": "Test User",
            "uploader_email": recipient_email,
            "audio_filename": "test_audio.wav",
            "status": "This is a test of the email notification system.",
            "transcription": [{"speaker": "Test", "transcript_english": "This is a test transcript."}]
        }

        test_call_details_url = f"{config.DASHBOARD_BASE_URL}/call/{sample_call_id}"
        # Call the email service directly with the sample data
        await email_service.send_analysis_complete_email(
            recipient_email=recipient_email,
            uploader_name="Test User",
            call_id=sample_call_id,
            analysis_json=sample_analysis_json,
            call_details_url=test_call_details_url
        )
        return {"message": f"Test email successfully sent to {recipient_email}. Please check your inbox."}
    except Exception as e:
        logger.error(f"Failed to send test email: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to send test email: {str(e)}")


@app.get("/api/analyse-lead-scoring", tags=["Analytics"])
async def analyse_lead_scoring(
        collection_name: str = "call_analysis",
        audio_service: AudioProcessingService = Depends(get_audio_service),
):
    """
    Analyze lead scoring data across all calls and segregated by sales channel.
    Returns aggregated statistics for transcript_based_scoring classifications.
    """
    logger.info(f"Starting lead scoring analysis for collection: {collection_name}")

    try:
        # Get the analysis results from the audio service
        analysis_results = await audio_service.analyze_lead_scoring_distribution(collection_name)

        return {
            "message": "Lead scoring analysis completed successfully",
            "collection_name": collection_name,
            "analysis_timestamp": datetime.now().isoformat(),
            **analysis_results
        }

    except Exception as e:
        logger.error(f"Error in lead scoring analysis: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to analyze lead scoring: {str(e)}")