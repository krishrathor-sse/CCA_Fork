import os
from typing import Optional, Dict, Any
from datetime import datetime

from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
from .logger import get_logger

logger = get_logger(__name__)


class MongoDBService:
    """Service for MongoDB operations to fetch lead and user data"""

    def __init__(self):
        self.username = os.getenv("MONGODB_USERNAME")
        self.password = os.getenv("MONGODB_PASSWORD")
        self.cluster_uri = os.getenv("MONGODB_CLUSTER_URI")

        if not all([self.username, self.password, self.cluster_uri]):
            raise ValueError(
                "MONGODB_USERNAME, MONGODB_PASSWORD, and MONGODB_CLUSTER_URI environment variables are required")

        # Construct connection string
        self.connection_string = f"mongodb+srv://{self.username}:{self.password}@{self.cluster_uri}/?retryWrites=true&w=majority"
        self.client = None

    async def connect(self):
        """Establish MongoDB connection"""
        if not self.client:
            self.client = AsyncIOMotorClient(self.connection_string)
            logger.info("MongoDB connection established")

    async def disconnect(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")

    async def get_lead_and_assigned_sc_details(self, lead_id: str) -> Optional[Dict[str, Any]]:
        """
        Fetch lead data and assigned sales consultant details from MongoDB

        Args:
            lead_id (str): The lead ID to search for

        Returns:
            Dict containing customer_first_name, sc_first_name, pin_code, meeting_start_time,
            created_at, lead_id, processed_at, and UTC_Timestamp
        """
        try:
            await self.connect()

            # Step 1: Search in cmsDb-solarsquare_prod_v1.lead collection
            cms_db = self.client["cmsDb-solarsquare_prod_v1"]
            lead_collection = cms_db["lead"]

            logger.info(f"Searching for lead_id: {lead_id}")
            lead_doc = await lead_collection.find_one({"lead_id": lead_id})

            if not lead_doc:
                logger.warning(f"No lead found with lead_id: {lead_id}")
                return None

            # Step 2: Extract lead data
            assigned_sc = lead_doc.get("assigned_sc")
            customer_first_name = lead_doc.get("customer", {}).get("first_name")

            # Extract pin code from site_address
            pin_code = lead_doc.get("site_address", {}).get("pin_code")

            # Extract meeting start time and created at
            meeting_start_time = lead_doc.get("meeting_start_time")
            created_at = lead_doc.get("createdAt")

            # Process meeting timestamp for processed_at and UTC_Timestamp
            meeting_timestamp, utc_timestamp = self._process_meeting_timestamp(meeting_start_time)

            # If processing failed, use current time as fallback
            if not meeting_timestamp or not utc_timestamp:
                from datetime import datetime
                from zoneinfo import ZoneInfo

                current_time = datetime.now(ZoneInfo("UTC"))
                meeting_timestamp = current_time.strftime("%d/%m/%y %H:%M:%S")
                utc_timestamp = meeting_timestamp.isoformat()
                logger.info(f"Using current time as fallback for timestamps")

            # Convert timestamps to Python timestamps if they exist (existing logic)
            created_timestamp = None

            if created_at:
                try:
                    # Handle different timestamp formats
                    if isinstance(created_at, str):
                        if 'T' in created_at and created_at.endswith('Z'):
                            # ISO format: 2025-10-25T13:28:09.802Z
                            dt = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                        else:
                            # Regular datetime string: 2025-10-10 05:18:47.385000
                            dt = datetime.fromisoformat(created_at)
                    else:
                        # If it's already a datetime object
                        dt = created_at

                    created_timestamp = dt.timestamp()
                except Exception as e:
                    logger.warning(f"Error parsing createdAt {created_at}: {e}")

            logger.info(
                f"Found lead: customer_name={customer_first_name}, assigned_sc={assigned_sc}, pin_code={pin_code}")

            if not assigned_sc:
                logger.warning(f"No assigned_sc found for lead_id: {lead_id}")
                return {
                    "customer_first_name": customer_first_name,
                    "sc_first_name": None,
                    "pin_code": pin_code,
                    "meeting_start_time": meeting_timestamp,
                    "created_at": created_timestamp,
                    "lead_id": lead_id,
                    "UTC_Timestamp": utc_timestamp
                }

            # Step 3: Search in userDb-solarsquare_prod_v1.users collection
            user_db = self.client["userDb-solarsquare_prod_v1"]
            users_collection = user_db["users"]

            # Convert assigned_sc to ObjectId if it's a string
            try:
                sc_object_id = ObjectId(assigned_sc) if isinstance(assigned_sc, str) else assigned_sc
            except Exception as e:
                logger.error(f"Invalid ObjectId for assigned_sc: {assigned_sc}, error: {e}")
                return {
                    "customer_first_name": customer_first_name,
                    "sc_first_name": None,
                    "pin_code": pin_code,
                    "meeting_start_time": meeting_timestamp,
                    "created_at": created_timestamp,
                    "lead_id": lead_id,
                    "UTC_Timestamp": utc_timestamp
                }

            logger.info(f"Searching for user with ObjectId: {sc_object_id}")
            user_doc = await users_collection.find_one({"_id": sc_object_id})

            if not user_doc:
                logger.warning(f"No user found with ObjectId: {sc_object_id}")
                return {
                    "customer_first_name": customer_first_name,
                    "sc_first_name": None,
                    "pin_code": pin_code,
                    "meeting_start_time": meeting_timestamp,
                    "created_at": created_timestamp,
                    "lead_id": lead_id,
                    "UTC_Timestamp": utc_timestamp
                }

            # Step 4: Extract firstName from user document
            sc_first_name = user_doc.get("firstName")

            logger.info(f"Found sales consultant: firstName={sc_first_name}")

            return {
                "customer_first_name": customer_first_name,
                "sc_first_name": sc_first_name,
                "pin_code": pin_code,
                "meeting_start_time": meeting_timestamp,
                "created_at": created_timestamp,
                "lead_id": lead_id,
                "UTC_Timestamp": utc_timestamp
            }

        except Exception as e:
            logger.error(f"Error fetching lead and SC details for lead_id {lead_id}: {e}", exc_info=True)
            return None
        finally:
            await self.disconnect()

    async def fetch_lead_details(self, lead_id: str) -> Optional[Dict[str, Any]]:
        """
        Fetch lead details by lead_id

        Args:
            lead_id (str): The lead ID to search for

        Returns:
            Lead document as a dictionary or None if not found
        """
        try:
            await self.connect()
            cms_db = self.client["cmsDb-solarsquare_prod_v1"]
            lead_collection = cms_db["lead"]

            logger.info(f"Fetching lead details for lead_id: {lead_id}")
            lead_doc = await lead_collection.find_one({"lead_id": lead_id})

            if not lead_doc:
                logger.warning(f"No lead found with lead_id: {lead_id}")
                return None

            return lead_doc

        except Exception as e:
            logger.error(f"Error fetching lead details for lead_id {lead_id}: {e}", exc_info=True)
            return None
        finally:
            await self.disconnect()

    def _process_meeting_timestamp(self, meeting_start_time: str) -> tuple:
        """
        Process meeting_start_time to extract processed_at and UTC_Timestamp.

        Args:
            meeting_start_time: ISO format timestamp string like "2025-10-26T06:39:13.942Z"

        Returns:
            Tuple of (processed_at, UTC_Timestamp) or (None, None) if processing fails
        """
        try:
            if not meeting_start_time or not isinstance(meeting_start_time, str):
                return None, None

            # Parse the ISO format timestamp
            meeting_datetime = datetime.fromisoformat(meeting_start_time.replace('Z', '+00:00'))

            # Format for processed_at and UTC_Timestamp
            processed_at = meeting_datetime.strftime("%d/%m/%y %H:%M:%S")
            utc_timestamp = meeting_datetime.isoformat()

            logger.info(f"Successfully processed meeting timestamp: {meeting_start_time} -> {processed_at}")
            return processed_at, utc_timestamp

        except (ValueError, AttributeError) as e:
            logger.warning(f"Error parsing meeting_start_time '{meeting_start_time}': {e}")
            return None, None

# Standalone function for easy usage
async def fetch_lead_and_sc_details(lead_id: str) -> Optional[Dict[str, Any]]:
    """
    Standalone function to fetch lead and assigned sales consultant details

    Args:
        lead_id (str): The lead ID to search for

    Returns:
        Dict containing customer_first_name, sc_first_name, and lead_id or None if error
    """
    mongodb_service = MongoDBService()
    
    return await mongodb_service.get_lead_and_assigned_sc_details(lead_id)


