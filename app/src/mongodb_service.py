import os
from typing import Optional, Dict, Any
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
            Dict containing customer_first_name and sc_first_name, or None if not found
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

            # Step 2: Extract assigned_sc and customer.first_name
            assigned_sc = lead_doc.get("assigned_sc")
            customer_first_name = lead_doc.get("customer", {}).get("first_name")

            logger.info(f"Found lead: customer_name={customer_first_name}, assigned_sc={assigned_sc}")

            if not assigned_sc:
                logger.warning(f"No assigned_sc found for lead_id: {lead_id}")
                return {
                    "customer_first_name": customer_first_name,
                    "sc_first_name": None,
                    "lead_id": lead_id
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
                    "lead_id": lead_id
                }

            logger.info(f"Searching for user with ObjectId: {sc_object_id}")
            user_doc = await users_collection.find_one({"_id": sc_object_id})

            if not user_doc:
                logger.warning(f"No user found with ObjectId: {sc_object_id}")
                return {
                    "customer_first_name": customer_first_name,
                    "sc_first_name": None,
                    "lead_id": lead_id
                }

            # Step 4: Extract firstName from user document
            sc_first_name = user_doc.get("firstName")

            logger.info(f"Found sales consultant: firstName={sc_first_name}")

            return {
                "customer_first_name": customer_first_name,
                "sc_first_name": sc_first_name,
                "lead_id": lead_id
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


