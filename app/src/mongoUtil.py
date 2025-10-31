from pymongo import MongoClient, UpdateOne, ReplaceOne
from typing import List, Dict, Optional

from app.core import config
from .logger import get_logger

logger = get_logger(__name__)


class MongoUtil:
    """A utility class for handling MongoDB operations with robust configuration and logging."""

    def __init__(self):
        """Initializes the MongoDB client and validates essential configuration."""
        self.mongo_uri = config.MONGO_URI
        self.db_name = config.MONGO_DB_NAME
        self.default_collection_name = config.MONGO_COLLECTION

        # --- VALIDATION ---
        # Ensure critical configuration variables are loaded from the .env file.
        if not self.mongo_uri or not self.db_name:
            logger.critical("MONGO_URI and MONGO_DB_NAME must be set in the .env file.")
            raise ValueError("MongoDB configuration is missing.")

        if not self.default_collection_name:
            logger.critical("Default MONGO_COLLECTION is not set in the .env file.")
            raise ValueError("Default MongoDB collection name is missing.")

        try:
            self.client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=5000)
            # The ismaster command is a lightweight way to check the connection.
            self.client.admin.command('ismaster')
            logger.info("Successfully connected to MongoDB.")
            self.db = self.client[self.db_name]
        except Exception as e:
            logger.critical(f"Failed to connect to MongoDB: {e}", exc_info=True)
            raise

    def _get_collection(self, collection_name: Optional[str] = None):
        """
        Gets a collection object, prioritizing the provided name, then falling back to the default.
        """
        target_name = collection_name or self.default_collection_name

        if not target_name:
            raise ValueError("No collection name was specified and no default collection is configured.")

        return self.db[target_name]

    def insert_documents(self, documents: List[Dict], collection_name: Optional[str] = None):
        """Inserts one or more documents into a specified collection."""
        if not documents:
            logger.warning("No documents provided to insert.")
            return

        collection = self._get_collection(collection_name)
        try:
            if len(documents) == 1:
                result = collection.insert_one(documents[0])
                logger.info(f"Inserted 1 document into '{collection.name}' with ID: {result.inserted_id}")
            else:
                result = collection.insert_many(documents, ordered=False)
                logger.info(f"Inserted {len(result.inserted_ids)} documents into '{collection.name}'")
        except Exception as e:
            logger.error(f"Failed to insert documents into '{collection.name}': {e}", exc_info=True)
            raise

    def update_documents(self, updates: List[Dict], collection_name: Optional[str] = None, upsert: bool = False):
        """Performs a bulk update operation on a specified collection."""
        if not updates:
            logger.warning("No updates provided to perform.")
            return

        collection = self._get_collection(collection_name)
        operations = [UpdateOne(u["filter"], u["update"], upsert=upsert) for u in updates]
        try:
            result = collection.bulk_write(operations, ordered=False)
            logger.info(
                f"DB update on '{collection.name}': "
                f"Matched={result.matched_count}, "
                f"Modified={result.modified_count}, "
                f"Upserted={result.upserted_count}"
            )
        except Exception as e:
            logger.error(f"Failed to update documents in '{collection.name}': {e}", exc_info=True)
            raise

    def upsert_document(self, query: Dict, document_data: Dict, collection_name: Optional[str] = None):
        """
        Updates a single document if it matches the query, otherwise inserts it.
        This prevents duplicate key errors by replacing the entire document.
        """
        collection = self._get_collection(collection_name)
        try:
            # ReplaceOne with upsert=True is the standard way to perform an upsert.
            # It will replace the entire document if found, or create it if not.
            result = collection.replace_one(query, document_data, upsert=True)

            if result.upserted_id:
                logger.info(f"Inserted new document into '{collection.name}' with ID: {result.upserted_id}")
            else:
                logger.info(f"Updated document in '{collection.name}' that matched query: {query}")
        except Exception as e:
            logger.error(f"Failed to upsert document in '{collection.name}': {e}", exc_info=True)
            raise

    def find_all_documents(self, collection_name: Optional[str] = None, query: Optional[Dict] = None):
        """
        Finds all documents in a collection that match the query.
        If no query is provided, returns all documents.
        """
        collection = self._get_collection(collection_name)
        try:
            query = query or {}
            documents = list(collection.find(query))
            logger.info(f"Found {len(documents)} documents in '{collection.name}'")
            return documents
        except Exception as e:
            logger.error(f"Failed to find documents in '{collection.name}': {e}", exc_info=True)
            raise

    def find_one_document(self, query: Dict, collection_name: Optional[str] = None):
        """
        Finds a single document that matches the query.
        """
        collection = self._get_collection(collection_name)
        try:
            document = collection.find_one(query)
            if document:
                logger.info(f"Found document in '{collection.name}' matching query: {query}")
            else:
                logger.info(f"No document found in '{collection.name}' matching query: {query}")
            return document
        except Exception as e:
            logger.error(f"Failed to find document in '{collection.name}': {e}", exc_info=True)
            raise