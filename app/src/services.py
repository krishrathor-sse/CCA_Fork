import json
import tempfile
import os
import shutil
import asyncio
import multiprocessing
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo
import librosa
from fastapi import UploadFile
from langsmith import traceable
import soundfile as sf
from .llm_service import LLMService
from .mongoUtil import MongoUtil
from .mongodb_service import fetch_lead_and_sc_details
from .Helper import Helper
from .logger import get_logger
from .s3_helper import S3Helper
from .email_service import EmailService, EmailServiceLocalSingleton
from app.core import config
from fastapi import HTTPException
logger = get_logger(__name__)


def transcribe_chunk_worker(chunk_info: dict):
    """
    A top-level worker function for multiprocessing. It creates its own clients,
    generates a pre-signed URL for a given S3 object key, transcribes, and cleans up.
    """
    try:
        s3_object_key = chunk_info['object_key']
        sequence = chunk_info['sequence']
        logger.info(f"Worker process {os.getpid()} starting on S3 object: {s3_object_key} (sequence: {sequence})")

        llm_service = LLMService()
        s3_helper = S3Helper()

        presigned_url = s3_helper.generate_presigned_url(s3_object_key)
        if not presigned_url:
            raise ValueError("Failed to generate presigned URL for chunk.")

        result = llm_service.transcribe_audio(presigned_url)
        return {
            'sequence': sequence,
            'transcription': result,
            'object_key': s3_object_key
        }
    except Exception as e:
        logger.error(f"Worker process {os.getpid()} failed on {s3_object_key}: {e}", exc_info=True)
        return {
            'sequence': chunk_info.get('sequence', -1),
            'error': str(e),
            'object_key': s3_object_key
        }
    finally:
        if 's3_helper' in locals():
            s3_helper.delete_from_s3(s3_object_key)


class AudioProcessingService:
    """Orchestrates the entire audio analysis pipeline using S3 for storage."""

    def __init__(self):
        self.llm_service = LLMService()
        self.db_util = MongoUtil()
        self.helper = Helper()
        self.s3_helper = S3Helper()
        self.email_service = EmailService()
        self.email_service_singleton = EmailServiceLocalSingleton()

    def split_audio_with_sequence(self, chunks_list):
        """Add sequence tracking to existing chunks"""
        sequenced_chunks = []
        for i, (chunk_name, chunk_path) in enumerate(chunks_list):
            sequenced_chunks.append({
                'sequence': i,
                'chunk_name': chunk_name,
                'chunk_path': chunk_path
            })
        return sequenced_chunks

    async def transcribe_chunks_with_order(self, sequenced_chunks):
        """Upload chunks to S3 and transcribe while preserving order"""
        chunk_infos = []

        # Upload chunks to S3 with sequence info
        for chunk_info in sequenced_chunks:
            local_chunk_path = str(config.TEMP_CHUNK_DIR / chunk_info['chunk_name'])
            chunk_object_key = f"chunks/{uuid.uuid4()}-{chunk_info['chunk_name']}"

            if self.s3_helper.upload_to_s3(local_chunk_path, chunk_object_key):
                chunk_infos.append({
                    'sequence': chunk_info['sequence'],
                    'object_key': chunk_object_key
                })

        # Process chunks with multiprocessing
        with multiprocessing.Pool(processes=multiprocessing.cpu_count() - 2) as pool:
            results = pool.map(transcribe_chunk_worker, chunk_infos)

        # Filter successful results and sort by sequence
        successful_results = []
        for result in results:
            if not (isinstance(result, dict) and 'error' in result):
                successful_results.append(result)

        # Sort by sequence before formatting
        sorted_results = sorted(successful_results, key=lambda x: x['sequence'])
        transcriptions = [r['transcription'] for r in sorted_results]

        return self.helper.format_results(transcriptions)

    @traceable(name="Full Audio Analysis Pipeline")
    async def process_full_audio_analysis(
            self,
            temp_file_path: str,
            original_filename: str,
            call_id: str,
            lead_id: str,
            uploader_email: str,
            uploader_name: str,
            sales_channel: str,
    ):
        """
        Handles the full pipeline in the background using a temp file path,
        sends an email upon completion, and cleans up the temp file.
        """
        logger.info(f"Starting background processing for Call ID: {call_id} using file: {temp_file_path}")
        try:
            # Fetch lead and SC details from MongoDB
            lead_details = await fetch_lead_and_sc_details(lead_id)
            customer_name = None
            sc_name = None
            lead_pincode=""

            if lead_details:
                customer_name = lead_details.get("customer_first_name")
                sc_name = lead_details.get("sc_first_name")
                lead_pincode = lead_details.get("pin_code", "")
                meeting_start_time = lead_details.get("meeting_start_time")
                logger.info(
                    f"Retrieved lead details - Customer: {customer_name}, SC: {sc_name}, Pincode: {lead_pincode}, Meeting Start Time: {meeting_start_time}")
                if meeting_start_time is None:
                    processed_dt = datetime.now(ZoneInfo("UTC")).strftime("%d/%m/%y %H:%M:%S")
                    utc_timestamp = datetime.now(ZoneInfo("UTC")).isoformat()
                else:
                    processed_dt = meeting_start_time
                    utc_timestamp = datetime.strptime(meeting_start_time, "%d/%m/%y %H:%M:%S").replace(
                        tzinfo=ZoneInfo("UTC")).isoformat()
            else:
                logger.warning(f"No lead details found for lead_id: {lead_id}")
                current_time = datetime.now(ZoneInfo("UTC"))
                processed_dt = current_time.strftime("%d/%m/%y %H:%M:%S")
                utc_timestamp = current_time.isoformat()

            # Pass the file path and filename down to the transcription stage.
            if not os.path.exists('transcription_debug.json'):
                transcription_result = await self._transcribe_audio(temp_file_path, original_filename)
                if transcription_result.get("error"):
                    logger.error(f"Transcription failed for Call ID {call_id}. Aborting.")
                    return
                else:
                    transcription_result["processed_at"] = processed_dt
                    transcription_result["UTC_Timestamp"] = utc_timestamp
            else:
                logger.info(f"Transcription data loading started from debug file for Call ID {call_id}")
                with open(f"transcription_debug.json", "r") as transcription_file:
                    current_time = datetime.now(ZoneInfo("UTC"))
                    transcription_content = json.load(transcription_file)
                    transcription_result = {
                        "transcription": transcription_content,
                        "audio_duration": 30.00,
                        "audio_filename": "test_audio.mp3",
                        "processed_at": processed_dt,
                        "UTC_Timestamp": utc_timestamp
                    }
                logger.info(f"Loaded transcription result from debug file for Call ID {call_id}.")

            transcription_result['call_id'] = call_id
            transcription_result['lead_id'] = lead_id
            transcription_result['uploader_name'] = uploader_name
            transcription_result['uploader_email'] = uploader_email

            # Add customer and SC details to the analysis result
            transcription_result['Customer Name'] = customer_name
            transcription_result['SC'] = sc_name

            analysis_result = await self._analyze_transcription(transcription_result, lead_pincode)
            analysis_result["sales_channel"] = sales_channel

            query = {"call_id": call_id}
            self.db_util.upsert_document(
                query=query,
                document_data=analysis_result,
                collection_name=config.MONGO_COLLECTION
            )
            logger.info(f"Successfully upserted full analysis for Call ID: {call_id}")

            if os.getenv("DEBUG", "True")=="True":
                await self.email_service_singleton.send_analysis_complete_email(
                    recipient_email=uploader_email,
                    uploader_name=uploader_name,
                    call_id=call_id,
                    analysis_json=analysis_result,
                    call_details_url=f"{config.DASHBOARD_BASE_URL}/call/{call_id}"
                )
            else:
                await self.email_service.send_analysis_complete_email(
                    recipient_email=uploader_email,
                    uploader_name=uploader_name,
                    call_id=call_id,
                    analysis_json=analysis_result,
                    call_details_url=f"{config.DASHBOARD_BASE_URL}/call/{call_id}"
                )

        except Exception as e:
            logger.error(f"Error in full audio analysis pipeline for Call ID {call_id}: {e}", exc_info=True)
        finally:
            # Crucial cleanup step: remove the persistent temp file created by the endpoint.
            if os.path.exists(temp_file_path):
                logger.info(f"Cleaning up temporary file: {temp_file_path}")
                os.remove(temp_file_path)

    @traceable(name="Audio Transcription Stage")
    async def _transcribe_audio(self, temp_file_path: str, original_filename: str):
        """
        This method now accepts a file path to a persistent temp file instead
        of a direct UploadFile object.
        """
        unique_object_key = f"uploads/{uuid.uuid4()}-{original_filename}"

        try:
            # The file is already saved, so we directly upload from the provided path.
            self.s3_helper.upload_to_s3(temp_file_path, unique_object_key)

            with sf.SoundFile(temp_file_path) as audio_file:
                sr = audio_file.samplerate
                total_frames = len(audio_file)
                duration = total_frames / sr if sr else 0.0

            # y, sr = librosa.load(temp_file_path, sr=None)
            # duration = librosa.get_duration(y=y, sr=sr)

            transcription_content = None
            if duration < 15 * 60:
                presigned_url = self.s3_helper.generate_presigned_url(unique_object_key)
                if not presigned_url: raise ValueError("Failed to get presigned URL.")
                transcription_content = self.llm_service.transcribe_audio(presigned_url)
            else:
                chunks_list = self.helper.slice_and_save_audio_librosa(temp_file_path)

                # Use sequence tracking for chunks
                sequenced_chunks = self.split_audio_with_sequence(chunks_list)
                transcription_content = await self.transcribe_chunks_with_order(sequenced_chunks)

            if not transcription_content:
                raise ValueError("Transcription failed or produced no content.")

            current_time = datetime.now(ZoneInfo("UTC"))
            final_result = {
                "transcription": transcription_content,
                "audio_duration": duration,
                "audio_filename": original_filename
            }
            query = {"audio_filename": original_filename}
            self.db_util.upsert_document(query, final_result, collection_name=config.MONGO_METADATA_COLLECTION)
            return final_result

        except Exception as e:
            logger.error(f"Error during audio transcription for {original_filename}: {e}", exc_info=True)
            return {"error": str(e)}
        finally:
            self.s3_helper.delete_from_s3(unique_object_key)
            # We no longer delete the temp file here; it's handled in the main pipeline method.
            shutil.rmtree(config.TEMP_CHUNK_DIR, ignore_errors=True)
            config.TEMP_CHUNK_DIR.mkdir(exist_ok=True)

    @traceable(name="Transcription Analysis Stage")
    async def _analyze_transcription(self, transcription_data: dict, pincode: str = None):
        logger.info(f"Starting analysis for {transcription_data.get('audio_filename')}")
        transcript_text = self.helper.transition_to_conversation(transcription_data['transcription'])

        ## Commenting out old YAML loading lines
        # persona_guidelines = self.helper.parse_questionnaire_yaml(config.PERSONA_QUESTIONNAIRE_FILE)
        # sop_points = self.helper.load_sop_scheduling_yaml(config.SOP_SCHEDULING_FILE)['points']
        # questionnaire = self.helper.parse_questionnaire_yaml(config.QUESTIONNAIRE_FILE)

        # tasks = [
        #     self.llm_service.agent_persona_analyzer(transcript_text, persona_guidelines),
        #     self.llm_service.agent_sop_adherence(transcript_text, sop_points),
        #     self.llm_service.agent_lead_scoring(transcript_text, questionnaire)
        # ]
        tasks = [
            self.llm_service.agent_persona_analyzer(transcript_text),
            self.llm_service.agent_sop_adherence(transcript_text),
            self.llm_service.agent_lead_scoring(transcript_text, pincode),
            self.llm_service.agent_coaching_report(transcript_text),
            self.llm_service.reviewer_nudges_analyzer(transcript_text),
        ]
        results = await asyncio.gather(*tasks)

        final_call_record = transcription_data.copy()
        update_payload = {}
        for res_dict in results:
            if isinstance(res_dict, dict):
                final_call_record.update(res_dict)
                update_payload.update(res_dict)

        query = {"audio_filename": final_call_record["audio_filename"]}
        update_op = {"$set": update_payload}

        self.db_util.update_documents(
            updates=[{"filter": query, "update": update_op}],
            collection_name=config.MONGO_METADATA_COLLECTION
        )
        logger.info(f"Successfully updated metadata for {final_call_record['audio_filename']} with analysis.")

        return final_call_record

    async def reprocess_existing_documents(self, source_collection: str, target_collection: str,
                                           mapping_file_path: str):
        """
        Read existing documents from specified MongoDB collection and reprocess them.
        """
        try:
            # Load customer name to lead_id mapping from JSON array
            with open(mapping_file_path, 'r') as f:
                mapping_data = json.load(f)

            # Convert array format to dictionary
            customer_name_to_lead_mapping = {}
            for item in mapping_data:
                customer_name = item.get("Customer Name")
                lead_id = item.get("leadid")
                if customer_name and lead_id:
                    customer_name_to_lead_mapping[customer_name] = lead_id

            logger.info(f"Loaded {len(customer_name_to_lead_mapping)} customer mappings from {mapping_file_path}")

            # Fetch all documents from source collection - use correct method name
            existing_documents = self.db_util.find_all_documents(
                collection_name=source_collection
            )

            logger.info(f"Found {len(existing_documents)} documents to reprocess from {source_collection}")

            processed_count = 0
            error_count = 0

            for doc in existing_documents:
                try:
                    # Extract customer name (try different possible field names)
                    customer_name = (
                            doc.get("Customer Name") or
                            doc.get("customer_name") or
                            doc.get("customer_first_name") or
                            doc.get("CustomerName")
                    )

                    if not customer_name:
                        logger.warning(f"No customer name found in document: {doc.get('audio_filename', 'unknown')}")
                        error_count += 1
                        continue

                    # Find lead_id from mapping (case-insensitive search)
                    lead_id = None
                    for mapped_name, mapped_id in customer_name_to_lead_mapping.items():
                        if customer_name.strip().lower() == mapped_name.strip().lower():
                            lead_id = mapped_id
                            break

                    if not lead_id:
                        logger.warning(f"No lead_id found for customer: {customer_name}")
                        error_count += 1
                        continue

                    # Create transcription data structure
                    current_time = datetime.now(ZoneInfo("UTC"))
                    transcription_data = {
                        "transcription": doc.get("transcription"),
                        "audio_duration": doc.get("audio_duration", 0.0),
                        "audio_filename": doc.get("audio_filename"),
                        "processed_at": doc.get("processed_at") or current_time.strftime("%d/%m/%y %H:%M:%S"),
                        "UTC_Timestamp": doc.get("UTC_Timestamp") or current_time.isoformat(),
                        "call_id": doc.get("call_id") or f"reprocess_{uuid.uuid4().hex[:8]}",
                        "lead_id": lead_id,
                        "Customer Name": customer_name
                    }

                    # Process the document
                    await self.reprocess_single_document(
                        transcription_data=transcription_data,
                        lead_id=lead_id,
                        customer_name=customer_name,
                        target_collection=target_collection
                    )

                    processed_count += 1
                    logger.info(
                        f"Successfully reprocessed document {processed_count} for customer: {customer_name} -> {lead_id}")

                except Exception as e:
                    logger.error(f"Error reprocessing document {doc.get('audio_filename', 'unknown')}: {e}",
                                 exc_info=True)
                    error_count += 1
                    continue

            logger.info(f"Reprocessing completed. Processed: {processed_count}, Errors: {error_count}")

        except Exception as e:
            logger.error(f"Error in reprocess_existing_documents: {e}", exc_info=True)

    async def reprocess_single_document(self, transcription_data: dict, lead_id: str, customer_name: str,
                                        target_collection: str):
        """
        Process a single document similar to process_full_audio_analysis but using existing transcription data.
        """
        try:
            call_id = transcription_data['call_id']
            logger.info(f"Reprocessing document for Call ID: {call_id}, Customer: {customer_name}")

            # Fetch lead and SC details from MongoDB
            lead_details = await fetch_lead_and_sc_details(lead_id)
            sc_name = None
            lead_pincode = ""

            if lead_details:
                customer_name = lead_details.get("customer_first_name")
                sc_name = lead_details.get("sc_first_name")
                lead_pincode = lead_details.get("pin_code", "")
                logger.info(
                    f"Retrieved lead details - Customer: {customer_name}, SC: {sc_name}, Pincode: {lead_pincode}")
            else:
                logger.warning(f"No lead details found for lead_id: {lead_id}")

            # Add SC details to transcription data - fix variable name
            transcription_data['SC'] = sc_name
            transcription_data['Customer Name'] = customer_name

            # Run analysis on existing transcription
            analysis_result = await self._analyze_transcription(transcription_data, lead_pincode)

            # Save to target collection
            query = {"call_id": call_id}
            self.db_util.upsert_document(
                query=query,
                document_data=analysis_result,
                collection_name=target_collection
            )

            logger.info(f"Successfully reprocessed and saved analysis for Call ID: {call_id}")

        except Exception as e:
            logger.error(f"Error in reprocess_single_document for call_id {transcription_data.get('call_id')}: {e}",
                         exc_info=True)

    async def reanalyze_sop_adherence(
            self,
            collection_name: str,
            call_id: str = None,
            limit: int = None
    ):
        """
        Rerun SOP adherence analysis on existing documents and update MongoDB.

        Args:
            collection_name: MongoDB collection to process
            call_id: Optional specific call_id to process (if None, processes all)
            limit: Optional limit on number of documents to process
        """
        try:
            # Build query filter
            query_filter = {}
            if call_id:
                query_filter["call_id"] = call_id

            # Fetch documents from MongoDB
            if call_id:
                documents = [self.db_util.find_one_document(query_filter, collection_name)]
                if not documents[0]:
                    logger.warning(f"No document found with call_id: {call_id}")
                    return {"processed": 0, "errors": 0, "message": "No document found"}
            else:
                documents = self.db_util.find_all_documents(
                    collection_name=collection_name
                )

            logger.info(f"Found {len(documents)} documents to reanalyze for SOP adherence")

            processed_count = 0
            error_count = 0

            for doc in documents:
                try:
                    # Extract transcription data
                    transcription = doc.get("transcription")
                    current_call_id = doc.get("call_id")

                    if not transcription:
                        logger.warning(f"No transcription found for call_id: {current_call_id}")
                        error_count += 1
                        continue

                    # Convert transcription to text format
                    transcript_text = self.helper.transition_to_conversation(transcription)

                    # Run SOP adherence analysis
                    logger.info(f"Reanalyzing SOP adherence for call_id: {current_call_id}")
                    sop_result = await self.llm_service.agent_sop_adherence(transcript_text)

                    if "error" in sop_result:
                        logger.error(f"SOP analysis failed for call_id {current_call_id}: {sop_result}")
                        error_count += 1
                        continue

                    # Update only the SOP-related fields in MongoDB
                    update_fields = {}
                    if "overall_pitch_score" in sop_result:
                        update_fields["overall_pitch_score"] = sop_result["overall_pitch_score"]
                    if "sectional_pitch_scores" in sop_result:
                        update_fields["sectional_pitch_scores"] = sop_result["sectional_pitch_scores"]
                    if "pitch_sop_detection" in sop_result:
                        update_fields["pitch_sop_detection"] = sop_result["pitch_sop_detection"]

                    # Add reanalysis timestamp
                    update_fields["sop_reanalyzed_at"] = datetime.now(ZoneInfo("UTC")).isoformat()

                    # Update document in MongoDB
                    query = {"call_id": current_call_id}
                    update_op = {"$set": update_fields}

                    self.db_util.update_documents(
                        updates=[{"filter": query, "update": update_op}],
                        collection_name=collection_name
                    )

                    processed_count += 1
                    logger.info(f"Successfully updated SOP analysis for call_id: {current_call_id}")

                except Exception as e:
                    logger.error(f"Error reanalyzing call_id {doc.get('call_id', 'unknown')}: {e}", exc_info=True)
                    error_count += 1
                    continue

            logger.info(f"SOP reanalysis completed. Processed: {processed_count}, Errors: {error_count}")

            return {
                "processed": processed_count,
                "errors": error_count,
                "total_documents": len(documents),
                "message": f"Successfully reanalyzed {processed_count} documents"
            }

        except Exception as e:
            logger.error(f"Error in reanalyze_sop_adherence: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Error during SOP reanalysis: {str(e)}"
            )

    async def reanalyze_reviewer_nudges_v1(
            self,
            collection_name: str,
            call_id: str = None,
            limit: int = None,
    ):
        """
        Recompute reviewer_nudges_v1 from stored transcripts (no re-transcription).
        """
        try:
            query_filter = {}
            if call_id:
                query_filter["call_id"] = call_id

            if call_id:
                documents = [self.db_util.find_one_document(query_filter, collection_name)]
                if not documents[0]:
                    logger.warning(f"No document found with call_id: {call_id}")
                    return {"processed": 0, "errors": 0, "message": "No document found"}
            else:
                documents = self.db_util.find_all_documents(
                    collection_name=collection_name
                )

            if limit is not None:
                documents = documents[:limit]

            logger.info(f"Found {len(documents)} documents for reviewer nudges v1 reanalysis")

            processed_count = 0
            error_count = 0

            for doc in documents:
                try:
                    transcription = doc.get("transcription")
                    current_call_id = doc.get("call_id")

                    if not transcription:
                        logger.warning(f"No transcription found for call_id: {current_call_id}")
                        error_count += 1
                        continue

                    transcript_text = self.helper.transition_to_conversation(transcription)
                    logger.info(f"Reanalyzing reviewer nudges v1 for call_id: {current_call_id}")
                    nudge_result = await self.llm_service.reviewer_nudges_analyzer(transcript_text)

                    inner = nudge_result.get("reviewer_nudges_v1")
                    if not isinstance(inner, dict) or inner.get("error"):
                        logger.error(
                            f"Reviewer nudges failed for call_id {current_call_id}: {inner}"
                        )
                        error_count += 1
                        continue

                    update_fields = {
                        "reviewer_nudges_v1": inner,
                        "reviewer_nudges_reanalyzed_at": datetime.now(ZoneInfo("UTC")).isoformat(),
                    }
                    query = {"call_id": current_call_id}
                    update_op = {"$set": update_fields}

                    self.db_util.update_documents(
                        updates=[{"filter": query, "update": update_op}],
                        collection_name=collection_name,
                    )

                    processed_count += 1
                    logger.info(
                        f"Successfully updated reviewer nudges v1 for call_id: {current_call_id}"
                    )

                except Exception as e:
                    logger.error(
                        f"Error reanalyzing reviewer nudges for call_id {doc.get('call_id', 'unknown')}: {e}",
                        exc_info=True,
                    )
                    error_count += 1
                    continue

            logger.info(
                f"Reviewer nudges v1 reanalysis done. Processed: {processed_count}, Errors: {error_count}"
            )

            return {
                "processed": processed_count,
                "errors": error_count,
                "total_documents": len(documents),
                "message": f"Successfully reanalyzed reviewer nudges for {processed_count} documents",
            }

        except Exception as e:
            logger.error(f"Error in reanalyze_reviewer_nudges_v1: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Error during reviewer nudges reanalysis: {str(e)}",
            )

    async def analyze_lead_scoring_distribution(self, collection_name: str) -> dict:
        """
        Analyze lead scoring distribution across all calls and by sales channel.
        Uses MongoUtil for database operations.
        """
        try:
            # Get all documents with transcript_based_scoring using existing utility
            query = {"transcript_based_scoring": {"$exists": True, "$ne": None}}
            documents = self.db_util.find_all_documents(collection_name=collection_name, query=query)

            logger.info(f"Found {len(documents)} documents with transcript_based_scoring")

            # Initialize counters
            overall_stats = {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0, "total_instances": 0, "total_calls": 0}
            is_stats = {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0, "total_instances": 0, "total_calls": 0}
            fs_stats = {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0, "total_instances": 0, "total_calls": 0}
            factor_breakdown = {}

            for doc in documents:
                sales_channel = doc.get("sales_channel", "Unknown")
                transcript_scoring = doc.get("transcript_based_scoring", [])

                if not isinstance(transcript_scoring, list):
                    continue

                # Count this call
                overall_stats["total_calls"] += 1
                if sales_channel == "IS":
                    is_stats["total_calls"] += 1
                elif sales_channel == "FS":
                    fs_stats["total_calls"] += 1

                # Process each scoring factor
                for scoring_item in transcript_scoring:
                    if not isinstance(scoring_item, dict):
                        continue

                    factor = scoring_item.get("factor", "Unknown")
                    classification = scoring_item.get("classification", "N/A")

                    # Normalize classification and update counters
                    if classification in ["Hot", "Moderate", "Cold", "N/A"]:
                        self._update_stats(overall_stats, classification)

                        if sales_channel == "IS":
                            self._update_stats(is_stats, classification)
                        elif sales_channel == "FS":
                            self._update_stats(fs_stats, classification)

                        # Factor-wise breakdown
                        self._update_factor_breakdown(factor_breakdown, factor, classification, sales_channel)

            # Calculate percentages using helper method
            overall_stats = self._add_percentages(overall_stats)
            is_stats = self._add_percentages(is_stats)
            fs_stats = self._add_percentages(fs_stats)

            # Add percentages to factor breakdown
            self._add_factor_percentages(factor_breakdown)

            result = {
                "summary": {
                    "total_calls_analyzed": overall_stats["total_calls"],
                    "total_scoring_instances": overall_stats["total_instances"],
                    "unique_factors": len(factor_breakdown)
                },
                "overall_distribution": overall_stats,
                "by_sales_channel": {"IS": is_stats, "FS": fs_stats},
                "factor_wise_breakdown": factor_breakdown
            }

            logger.info(
                f"Lead scoring analysis completed: {overall_stats['total_calls']} calls, {overall_stats['total_instances']} instances")
            return result

        except Exception as e:
            logger.error(f"Error analyzing lead scoring distribution: {e}", exc_info=True)
            raise e

    def _update_stats(self, stats: dict, classification: str):
        """Helper method to update classification counters"""
        stats[classification] += 1
        stats["total_instances"] += 1

    def _update_factor_breakdown(self, factor_breakdown: dict, factor: str, classification: str, sales_channel: str):
        """Helper method to update factor-wise breakdown"""
        if factor not in factor_breakdown:
            factor_breakdown[factor] = {
                "overall": {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0, "total": 0},
                "IS": {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0, "total": 0},
                "FS": {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0, "total": 0}
            }

        factor_breakdown[factor]["overall"][classification] += 1
        factor_breakdown[factor]["overall"]["total"] += 1

        if sales_channel in ["IS", "FS"]:
            factor_breakdown[factor][sales_channel][classification] += 1
            factor_breakdown[factor][sales_channel]["total"] += 1

    def _add_percentages(self, stats: dict) -> dict:
        """Helper method to calculate percentages"""
        total = stats["total_instances"]
        if total > 0:
            stats["percentages"] = {
                "Hot": round((stats["Hot"] / total) * 100, 2),
                "Moderate": round((stats["Moderate"] / total) * 100, 2),
                "Cold": round((stats["Cold"] / total) * 100, 2),
                "N/A": round((stats["N/A"] / total) * 100, 2)
            }
        else:
            stats["percentages"] = {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0}
        return stats

    def _add_factor_percentages(self, factor_breakdown: dict):
        """Helper method to add percentages to factor breakdown"""
        for factor in factor_breakdown:
            for channel in ["overall", "IS", "FS"]:
                total = factor_breakdown[factor][channel]["total"]
                if total > 0:
                    factor_breakdown[factor][channel]["percentages"] = {
                        "Hot": round((factor_breakdown[factor][channel]["Hot"] / total) * 100, 2),
                        "Moderate": round((factor_breakdown[factor][channel]["Moderate"] / total) * 100, 2),
                        "Cold": round((factor_breakdown[factor][channel]["Cold"] / total) * 100, 2),
                        "N/A": round((factor_breakdown[factor][channel]["N/A"] / total) * 100, 2)
                    }
                else:
                    factor_breakdown[factor][channel]["percentages"] = {"Hot": 0, "Moderate": 0, "Cold": 0, "N/A": 0}