#!/usr/bin/env python3
"""
Simple API test script.

Reads API_BASE_URL (default: http://localhost:8000) and HACKATHON_API_TOKEN
from the environment or .env file.
"""
import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()


def test_api():
    """Test the API endpoints."""
    base_url = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
    bearer_token = os.getenv("HACKATHON_API_TOKEN", "")

    if not bearer_token:
        print("Error: HACKATHON_API_TOKEN environment variable is not set.")
        sys.exit(1)

    print(f"Testing Hackathon API at {base_url}")
    print("=" * 50)

    # Test 1: Health check
    print("1. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health", timeout=10)
        if response.status_code == 200:
            print("   PASS Health check passed")
            data = response.json()
            print(f"   Service: {data.get('service', data.get('status', 'Unknown'))}")
        else:
            print(f"   FAIL Health check failed: {response.status_code}")
    except Exception as e:
        print(f"   FAIL Health check error: {e}")

    # Test 2: Main endpoint
    print("\n2. Testing main endpoint...")
    headers = {
        "Authorization": f"Bearer {bearer_token}",
        "Content-Type": "application/json",
    }

    payload = {
        "documents": "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf",
        "questions": ["What is this document about?"],
    }

    try:
        response = requests.post(f"{base_url}/hackrx/run", headers=headers, json=payload, timeout=60)
        if response.status_code == 200:
            print("   PASS Main endpoint working")
            data = response.json()
            if "answers" in data:
                print("   Response format: Correct (answers array present)")
                print(f"   Answer preview: {data['answers'][0][:100]}...")
            else:
                print("   FAIL Invalid response format")
        else:
            print(f"   FAIL Main endpoint failed: {response.status_code}")
            print(f"   Response: {response.text}")
    except Exception as e:
        print(f"   FAIL Main endpoint error: {e}")

    # Test 3: Authentication
    print("\n3. Testing authentication...")
    try:
        response = requests.post(f"{base_url}/hackrx/run", json=payload, timeout=10)
        if response.status_code in [401, 403]:
            print("   PASS Authentication required (correctly rejected)")
        else:
            print(f"   FAIL Authentication not enforced: {response.status_code}")
    except Exception as e:
        print(f"   FAIL Auth test error: {e}")

    print("\n" + "=" * 50)
    print("API SUMMARY:")
    print(f"Webhook URL: {base_url}/hackrx/run")
    print("\nUsage Example:")
    print("curl -X POST \\")
    print(f'  "{base_url}/hackrx/run" \\')
    print('  -H "Authorization: Bearer $HACKATHON_API_TOKEN" \\')
    print('  -H "Content-Type: application/json" \\')
    print('  -d \'{"documents": "https://example.com/doc.pdf", "questions": ["What is this about?"]}\'')


if __name__ == "__main__":
    test_api()
