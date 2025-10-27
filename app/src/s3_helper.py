import boto3
from botocore.exceptions import ClientError
from app.core import config
from .logger import get_logger

logger = get_logger(__name__)

class S3Helper:
    """A helper class for all Amazon S3 interactions."""

    def __init__(self):
        """Initializes the S3 client."""
        try:
            self.s3_client = boto3.client(
                's3',
                aws_access_key_id=config.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=config.AWS_SECRET_ACCESS_KEY,
                region_name=config.AWS_REGION
            )
            self.bucket_name = config.S3_BUCKET_NAME
            logger.info(f"Successfully initialized S3 client for bucket: {self.bucket_name}")
        except Exception as e:
            logger.critical(f"Failed to initialize S3 client: {e}", exc_info=True)
            raise

    def upload_to_s3(self, local_file_path: str, destination_object_key: str) -> bool:
        """
        Uploads a local file to the S3 bucket.

        Returns:
            True if upload was successful, else False.
        """
        try:
            logger.info(f"Uploading {local_file_path} to s3://{self.bucket_name}/{destination_object_key}...")
            self.s3_client.upload_file(local_file_path, self.bucket_name, destination_object_key)
            logger.info("Successfully uploaded file to S3.")
            return True
        except ClientError as e:
            logger.error(f"Failed to upload {local_file_path} to S3: {e}", exc_info=True)
            return False
        except FileNotFoundError:
            logger.error(f"Local file not found for S3 upload: {local_file_path}")
            return False

    def generate_presigned_url(self, object_key: str, expiration: int = 3600) -> str | None:
        """
        Generate a presigned URL to share an S3 object.

        Returns:
            The presigned URL as a string, or None if error.
        """
        try:
            response = self.s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': self.bucket_name, 'Key': object_key},
                ExpiresIn=expiration  # URL expires in 1 hour
            )
            return response
        except ClientError as e:
            logger.error(f"Failed to generate presigned URL for {object_key}: {e}", exc_info=True)
            return None

    def delete_from_s3(self, object_key: str):
        """Deletes an object from the S3 bucket."""
        try:
            logger.info(f"Deleting s3://{self.bucket_name}/{object_key} from S3...")
            self.s3_client.delete_object(Bucket=self.bucket_name, Key=object_key)
            logger.info(f"Successfully deleted object: {object_key}")
        except ClientError as e:
            logger.error(f"Failed to delete {object_key} from S3: {e}", exc_info=True)
