import os
import json
from typing import Optional, Dict, Any
import boto3
from botocore.exceptions import BotoCoreError, ClientError

from .logger import InfoLogger, ErrorLogger

class S3AudioStore:
    def __init__(
        self
    ):
        region_name = os.getenv("AWS_REGION", "ap-south-1")
        self.bucket = os.getenv("S3_BUCKET_NAME", "sse-eldata")
        self.client =  boto3.client(
            "s3",
            region_name=region_name,
        )
        self.logger = InfoLogger(__name__)
        self.error_logger = ErrorLogger("error")

    def get_audio(self, key: str) -> Optional[bytes]:
        """Fetches an audio file from S3 by its key.
        Args:
            key (str): The S3 object key for the audio file.
        Returns:
            Optional[bytes]: The audio file content as bytes, or None if not found or error occurs.
        """
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            return response['Body'].read()
        except (BotoCoreError, ClientError) as e:
            self.error_logger.log(f"Error fetching audio from S3: {e}")
            return None
        
    def upload_transcription(self, key: str, transcription: Dict[str, Any]) -> bool:
        """Uploads a transcription JSON to S3. 
        Args:
            key (str): The S3 object key where the transcription will be stored. it is a folder path
            transcription (Dict[str, Any]): The transcription data to upload.
        Returns:
            bool: True if upload was successful, False otherwise.
        """
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=json.dumps(transcription),
                ContentType="application/json"
            )
            return True
        except (BotoCoreError, ClientError) as e:
            self.error_logger.log(f"Error uploading transcription to S3: {e}")
            return False