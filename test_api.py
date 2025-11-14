import requests
import json

# Test questions based on the assignment
test_questions = [
    "When is Layla planning her trip to London?",
    "How many cars does Vikram Desai have?",
    "What are Amira's favorite restaurants?",
    "Who is planning to visit Europe?",
    "What does Sarah do for work?"
]

def test_api(base_url="http://localhost:8000"):
    """Test the QA API with sample questions"""
    
    print("=" * 60)
    print("Aurora QA System Test")
    print("=" * 60)
    
    # Test health check
    print("\n1. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"✓ Health check: {response.json()}")
    except Exception as e:
        print(f"✗ Health check failed: {e}")
        return
    
    # Test questions
    print("\n2. Testing question answering...")
    for i, question in enumerate(test_questions, 1):
        print(f"\n[Question {i}]")
        print(f"Q: {question}")
        
        try:
            response = requests.post(
                f"{base_url}/ask",
                json={"question": question},
                timeout=30
            )
            
            if response.status_code == 200:
                answer = response.json()["answer"]
                print(f"A: {answer}")
                print("✓ Success")
            else:
                print(f"✗ Error: {response.status_code} - {response.text}")
                
        except requests.exceptions.Timeout:
            print("✗ Request timed out")
        except Exception as e:
            print(f"✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)

if __name__ == "__main__":
    import sys
    
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    test_api(base_url)
