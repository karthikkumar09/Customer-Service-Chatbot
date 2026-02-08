#!/usr/bin/env python3
"""
Test the chatbot performance and response times
"""

from src.chatbot import CustomerServiceChatbot
import time

def test_chatbot():
    print("Loading chatbot...")
    chatbot = CustomerServiceChatbot()
    
    test_queries = [
        "Hello",
        "Where is my order?",
        "What are your store hours?",
        "Do you have this product in stock?",
        "What is your return policy?",
        "Can I pay with credit card?",
        "Thank you",
        "Goodbye"
    ]
    
    print("\n" + "="*70)
    print("CHATBOT PERFORMANCE TEST")
    print("="*70)
    
    total_time = 0
    results = []
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Test {i}/{len(test_queries)}]")
        print(f"Query: {query}")
        
        result = chatbot.get_response(query)
        total_time += result['response_time']
        
        print(f"Response: {result['response']}")
        print(f"Intent: {result['intent']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Response Time: {result['response_time']*1000:.1f}ms")
        
        results.append(result)
    
    # Performance metrics
    avg_time = total_time / len(test_queries)
    max_time = max(r['response_time'] for r in results)
    min_time = min(r['response_time'] for r in results)
    avg_confidence = sum(r['confidence'] for r in results) / len(results)
    
    print("\n" + "="*70)
    print("PERFORMANCE SUMMARY")
    print("="*70)
    print(f"Total Queries: {len(test_queries)}")
    print(f"Average Response Time: {avg_time*1000:.1f}ms")
    print(f"Min Response Time: {min_time*1000:.1f}ms")
    print(f"Max Response Time: {max_time*1000:.1f}ms")
    print(f"Average Confidence: {avg_confidence:.2%}")
    print(f"All responses < 2 seconds: {'✓ YES' if max_time < 2.0 else '✗ NO'}")
    print("="*70)

if __name__ == "__main__":
    test_chatbot()