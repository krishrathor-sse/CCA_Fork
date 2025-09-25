import os
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne, ReturnDocument
from bson import ObjectId
from typing import List, Dict, Optional, Union

class MongoUtil:
    def __init__(
        self,
        mongo_uri: Optional[str] = None,
        db_name: Optional[str] = None,
        collection_name: Optional[str] = None,
        dotenv_path: Optional[str] = None,
    ):
        # Load .env early
        if dotenv_path:
            load_dotenv(dotenv_path)
        else:
            load_dotenv()

        # Prefer explicit args, fallback to env
        self.mongo_uri = mongo_uri or os.getenv("MONGO_URI")
        self.db_name = db_name or os.getenv("MONGO_DB_NAME")
        self.collection_name = collection_name or os.getenv("MONGO_COLLECTION_NAME")

        # Validate config to avoid None indexing errors
        if not self.mongo_uri:
            raise ValueError("MONGO_URI is required but not set.")
        if not self.db_name:
            raise ValueError("MONGO_DB_NAME is required but not set.")
        if not self.collection_name:
            raise ValueError("MONGO_COLLECTION_NAME is required but not set.")

        self.client = self._get_mongo_client()

    def _get_mongo_client(self) -> MongoClient:
        return MongoClient(self.mongo_uri)

    def _get_collection(self):
        # Centralized place; raises clear errors if misconfigured
        if not isinstance(self.db_name, str) or not self.db_name:
            raise ValueError(f"Invalid db name: {self.db_name!r}")
        if not isinstance(self.collection_name, str) or not self.collection_name:
            raise ValueError(f"Invalid collection name: {self.collection_name!r}")
        db = self.client[self.db_name]
        return db[self.collection_name]

    # -------------------------
    # ObjectId helpers
    # -------------------------
    @staticmethod
    def _stringify_object_ids(obj):
        """Recursively convert bson.ObjectId to str for JSON safety."""
        if isinstance(obj, dict):
            return {k: MongoUtil._stringify_object_ids(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [MongoUtil._stringify_object_ids(v) for v in obj]
        if isinstance(obj, ObjectId):
            return str(obj)
        return obj

    @staticmethod
    def to_object_id(value: Union[str, ObjectId, None]) -> Optional[ObjectId]:
        """Convert a hex string to ObjectId; pass through if already ObjectId; None stays None."""
        if value is None or isinstance(value, ObjectId):
            return value
        return ObjectId(value)

    def fetch_documents(
        self,
        query: Optional[Dict] = None,
        projection: Optional[Dict] = None,
        sort: Optional[List[tuple]] = None,
        limit: Optional[int] = None,
    ) -> List[Dict]:
        col = self._get_collection()
        if query is None:
            query = {}
        cursor = col.find(query, projection)
        if sort:
            cursor = cursor.sort(sort)
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)

    def insert_documents(self, documents: List[Dict], return_ids: bool = False) -> Optional[List[str]]:
        if not documents:
            print("No documents to insert.")
            return None
        col = self._get_collection()
        if len(documents) == 1:
            result = col.insert_one(documents[0])
            print(f"Inserted 1 document into {self.collection_name}")
            return [str(result.inserted_id)] if return_ids else None
        else:
            result = col.insert_many(documents)
            print(f"Inserted {len(documents)} documents into {self.collection_name}")
            return [str(_id) for _id in result.inserted_ids] if return_ids else None

    def update_documents(
        self,
        updates: List[Dict[str, Union[Dict, str]]],
        upsert: bool = False,
        return_upserted_ids: bool = False,
    ) -> Optional[Dict[int, str]]:
        """
        Perform bulk updates. If upsert=True, you can get upserted ids by setting return_upserted_ids.

        Returns a mapping of bulk operation index -> upserted _id (as str) when return_upserted_ids is True, else None.
        Note: For matched (non-upsert) updates, MongoDB does not return ids; consider using find_one_and_update for that use-case.
        """
        if not updates:
            print("No updates to perform.")
            return None
        col = self._get_collection()
        operations = [UpdateOne(u["filter"], u["update"], upsert=upsert) for u in updates]
        result = col.bulk_write(operations)
        print(
            f"Matched {result.matched_count}, Modified {result.modified_count}, Upserted {len(result.upserted_ids)}"
        )
        if return_upserted_ids and result.upserted_ids:
            return {idx: str(oid) for idx, oid in result.upserted_ids.items()}
        return None

    def upsert_one_and_return(
        self,
        filter: Dict,
        update: Dict,
        projection: Optional[Dict] = None,
    ) -> Dict:
        """
        Upsert a single document and return the updated document (after update), with ObjectIds stringified.
        Useful when you need the _id regardless of whether it was inserted or updated.
        """
        col = self._get_collection()
        doc = col.find_one_and_update(
            filter=filter,
            update=update,
            upsert=True,
            return_document=ReturnDocument.AFTER,
            projection=projection,
        )
        return self._stringify_object_ids(doc) if doc else {}

    def update_one_and_return(
        self,
        filter: Dict,
        update: Dict,
        projection: Optional[Dict] = None,
        upsert: bool = False,
    ) -> Dict:
        """
        Update a single document and return the updated document (after update), with ObjectIds stringified.
        Set upsert=True if you want to create when missing; for guaranteed id return, prefer upsert_one_and_return.
        """
        col = self._get_collection()
        doc = col.find_one_and_update(
            filter=filter,
            update=update,
            upsert=upsert,
            return_document=ReturnDocument.AFTER,
            projection=projection,
        )
        return self._stringify_object_ids(doc) if doc else {}

    def delete_documents(self, query: Dict) -> None:
        col = self._get_collection()
        result = col.delete_many(query)
        print(f"Deleted {result.deleted_count} documents from {self.collection_name}")

