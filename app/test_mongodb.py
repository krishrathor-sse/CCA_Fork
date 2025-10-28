import asyncio
import sys
import os
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

# Add the current directory to Python path to find the app module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.src.mongodb_service import fetch_lead_and_sc_details

async def test_mongodb_method():
    """Test the MongoDB method with a specific lead ID"""

    # Replace with your actual lead ID
    test_lead_id = "your_lead_id_here"

    print(f"Testing MongoDB method with lead_id: {test_lead_id}")

    try:
        result = await fetch_lead_and_sc_details(test_lead_id)

        if result:
            print("✅ Success! Retrieved data:")
            print(f"  Customer Name: {result.get('customer_first_name')}")
            print(f"  SC Name: {result.get('sc_first_name')}")
            print(f"  Pin Code: {result.get('pin_code')}")
            print(f"  Meeting Start Time: {result.get('meeting_start_time')}")
            print(f"  Created At: {result.get('created_at')}")
            print(f"  Lead ID: {result.get('lead_id')}")
        else:
            print("❌ No data found or error occurred")

    except Exception as e:
        print(f"❌ Error testing method: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_mongodb_method())