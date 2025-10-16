import json
import tempfile
import os
from fastapi_mail import FastMail, MessageSchema, ConnectionConfig
from app.core import config
from .logger import get_logger

logger = get_logger(__name__)


class EmailService:
    """Handles sending email notifications."""

    def __init__(self):
        """Initializes the connection configuration for the mail server."""

        # Construct the 'From' address with a display name if provided in the config.
        from_header = config.MAIL_FROM
        if config.MAIL_FROM_NAME:
            from_header = f"{config.MAIL_FROM_NAME} <{config.MAIL_FROM}>"

        self.conf = ConnectionConfig(
            MAIL_USERNAME=config.MAIL_USERNAME,
            MAIL_PASSWORD=config.MAIL_PASSWORD,
            MAIL_FROM=from_header,  # Use the formatted 'From' address
            MAIL_PORT=config.MAIL_PORT,
            MAIL_SERVER=config.MAIL_SERVER,
            MAIL_STARTTLS=config.MAIL_STARTTLS,
            MAIL_SSL_TLS=config.MAIL_SSL_TLS,
            USE_CREDENTIALS=True,
            VALIDATE_CERTS=True
        )

    async def send_analysis_complete_email(
            self,
            recipient_email: str,
            uploader_name: str,
            call_id: str,
            analysis_json: dict,
            call_details_url: str
    ):
        """
        Sends an email with the completed analysis as a JSON attachment.
        """
        logger.info(f"Preparing to send analysis complete email to: {recipient_email}")
        temp_attachment_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, mode='w', suffix='.json', encoding='utf-8',
                                             dir=config.TEMP_DIR) as tmp:
                json.dump(analysis_json, tmp, indent=2)
                temp_attachment_path = tmp.name

            logger.info(f"Created temporary attachment file at: {temp_attachment_path}")

            subject = f"Your Audio Analysis is Complete | Call ID: {call_id}"

            body = f"""
            Hi {uploader_name},

            The analysis for your recently uploaded audio file is complete.

            Call ID: {call_id}
            Lead ID: {analysis_json.get('lead_id', 'N/A')}

            The full analysis report is attached to this email as a JSON file.
            Access the call analysis dashboard here: {call_details_url}

            Thank you,
            {config.MAIL_FROM_NAME or "The Team"}
            """

            message = MessageSchema(
                subject=subject,
                recipients=[recipient_email],
                body=body,
                subtype="plain",
                attachments=[temp_attachment_path]
            )

            fm = FastMail(self.conf)
            await fm.send_message(message)
            logger.info(f"Successfully sent email notification to {recipient_email} for Call ID {call_id}.")

        except Exception as e:
            logger.error(f"Failed to send email for Call ID {call_id} to {recipient_email}: {e}", exc_info=True)
        finally:
            if temp_attachment_path and os.path.exists(temp_attachment_path):
                logger.info(f"Cleaning up temporary attachment file: {temp_attachment_path}")
                os.remove(temp_attachment_path)

