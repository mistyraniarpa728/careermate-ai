"""
Comprehensive verification test suite for CareerMate AI Chatbot Bugfix.
Validates:
Test A: Send one question.
Test B: Send a second question in the same conversation.
Test C: Send five consecutive questions in a single thread.
Test D: Resume conversation after reload/fetch.
Test E: Start a new conversation thread.
Test F: Test two different users independently (isolation).
Test G: Test a longer question (up to 1,500 chars).
Test H: Simulate a timeout and verify recovery.
"""

import os
import sys
import time
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'careermate_core.settings')
django.setup()

from unittest.mock import patch
from apps.accounts.models import User, UserProfile
from apps.chat.services import ChatService
from apps.chat.models import ChatConversation, ChatMessage
from apps.ai_services.client import GeminiService
from apps.ai_services.exceptions import AIUnavailableError


def run_all_tests():
    print("=" * 70)
    print("CAREERMATE AI CHATBOT SYSTEM VERIFICATION (TESTS A-H)")
    print("=" * 70)
    results = {}

    # Setup User 1 and User 2
    user1, _ = User.objects.get_or_create(
        email="chat_tester_alpha@example.com",
        defaults={"first_name": "Rahim", "last_name": "Uddin"}
    )
    profile1, _ = UserProfile.objects.get_or_create(
        user=user1,
        defaults={"headline": "Aspiring Django Developer", "target_career": "Backend Engineer", "city": "Dhaka"}
    )

    user2, _ = User.objects.get_or_create(
        email="chat_tester_beta@example.com",
        defaults={"first_name": "Karim", "last_name": "Chowdhury"}
    )
    profile2, _ = UserProfile.objects.get_or_create(
        user=user2,
        defaults={"headline": "Data Analyst Graduate", "target_career": "Data Scientist", "city": "Chittagong"}
    )

    # Clean previous test conversations
    ChatConversation.objects.filter(profile__in=[profile1, profile2]).delete()

    service = GeminiService()
    print(f"Configured Model: {service.DEFAULT_MODEL}")
    print(f"Configured Timeout: {service.timeout_seconds}s")
    print(f"Fallback Model: {service.FALLBACK_MODEL}")
    print("-" * 70)

    # --------------------------------------------------------------------------
    # Test A: Send one question
    # --------------------------------------------------------------------------
    print("\n[TEST A] Sending first question...")
    conv1 = ChatService.create_new_conversation(profile1, title="Test Conversation A")
    t0 = time.time()
    try:
        u1, a1 = ChatService.send_user_message(conv1, "What are the core technical skills needed for a Python backend role in Dhaka?", ai_service=service)
        latency = time.time() - t0
        print(f" -> SUCCESS in {latency:.2f}s | Reply length: {len(a1.message_text)} chars")
        print(f" -> Snippet: {a1.message_text[:90]}...")
        results["Test A"] = f"PASS ({latency:.2f}s)"
    except Exception as e:
        print(f" -> FAILED: {type(e).__name__}: {e}")
        results["Test A"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # Test B: Send a second question in the same conversation
    # --------------------------------------------------------------------------
    print("\n[TEST B] Sending second question in the same conversation thread...")
    t0 = time.time()
    try:
        u2, a2 = ChatService.send_user_message(conv1, "Can you provide 2 specific project ideas using PostgreSQL and Docker for that?", ai_service=service)
        latency = time.time() - t0
        print(f" -> SUCCESS in {latency:.2f}s | Reply length: {len(a2.message_text)} chars")
        print(f" -> Snippet: {a2.message_text[:90]}...")
        results["Test B"] = f"PASS ({latency:.2f}s)"
    except Exception as e:
        print(f" -> FAILED: {type(e).__name__}: {e}")
        results["Test B"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # Test C: Send five consecutive questions in a single conversation
    # --------------------------------------------------------------------------
    print("\n[TEST C] Sending 5 consecutive questions in a single conversation...")
    conv_multi = ChatService.create_new_conversation(profile1, title="5-Turn Endurance Test")
    prompts = [
        "What is the difference between synchronous and asynchronous Django views?",
        "When should I use Celery with Redis in Django?",
        "How do database indexing and EXPLAIN analyze work in PostgreSQL?",
        "What security headers should I always configure before production deployment?",
        "How do I prepare for a live system design interview in 2 weeks?"
    ]
    test_c_pass = True
    c_latencies = []
    for idx, p in enumerate(prompts, start=1):
        t0 = time.time()
        try:
            u, a = ChatService.send_user_message(conv_multi, p, ai_service=service)
            dt = time.time() - t0
            c_latencies.append(dt)
            print(f" -> Turn {idx}/5 SUCCESS in {dt:.2f}s: {a.message_text[:60]}...")
        except Exception as e:
            print(f" -> Turn {idx}/5 FAILED: {type(e).__name__}: {e}")
            test_c_pass = False
            break

    if test_c_pass:
        avg_dt = sum(c_latencies) / len(c_latencies)
        results["Test C"] = f"PASS (5 turns completed, avg latency: {avg_dt:.2f}s)"
    else:
        results["Test C"] = "FAIL"

    # --------------------------------------------------------------------------
    # Test D: Refresh the page and continue the conversation
    # --------------------------------------------------------------------------
    print("\n[TEST D] Simulating page refresh and continuing existing conversation...")
    t0 = time.time()
    try:
        reloaded_conv = ChatService.get_or_create_active_conversation(profile1, conversation_id=conv1.id)
        msg_count_before = reloaded_conv.messages.count()
        u_d, a_d = ChatService.send_user_message(reloaded_conv, "Thanks! Which Bangladeshi tech companies often hire junior Python developers?", ai_service=service)
        latency = time.time() - t0
        msg_count_after = reloaded_conv.messages.count()
        print(f" -> Reloaded conversation ID {reloaded_conv.id} had {msg_count_before} messages, now has {msg_count_after} messages.")
        print(f" -> SUCCESS in {latency:.2f}s | Reply: {a_d.message_text[:80]}...")
        results["Test D"] = f"PASS ({latency:.2f}s)"
    except Exception as e:
        print(f" -> FAILED: {type(e).__name__}: {e}")
        results["Test D"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # Test E: Start a new conversation
    # --------------------------------------------------------------------------
    print("\n[TEST E] Starting a brand new conversation thread...")
    t0 = time.time()
    try:
        conv_new = ChatService.create_new_conversation(profile1, title="New Career Track: DevOps")
        u_e, a_e = ChatService.send_user_message(conv_new, "I am considering transitioning from Django to Cloud DevOps. What certifications should I consider?", ai_service=service)
        latency = time.time() - t0
        print(f" -> SUCCESS in {latency:.2f}s | Title updated to: '{conv_new.title}'")
        print(f" -> Reply: {a_e.message_text[:80]}...")
        results["Test E"] = f"PASS ({latency:.2f}s)"
    except Exception as e:
        print(f" -> FAILED: {type(e).__name__}: {e}")
        results["Test E"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # Test F: Test two different users independently
    # --------------------------------------------------------------------------
    print("\n[TEST F] Testing User 1 (Rahim) and User 2 (Karim) cross-tenant isolation...")
    t0 = time.time()
    try:
        conv_u2 = ChatService.create_new_conversation(profile2, title="Data Science Career Plan")
        u_f, a_f = ChatService.send_user_message(conv_u2, "What Python libraries should I master for Data Analysis in Chittagong?", ai_service=service)
        
        # Verify isolation: User 1 cannot see User 2's conversations
        u1_conv_ids = set(profile1.chat_conversations.values_list('id', flat=True))
        u2_conv_ids = set(profile2.chat_conversations.values_list('id', flat=True))
        overlap = u1_conv_ids.intersection(u2_conv_ids)
        assert len(overlap) == 0, f"Cross-tenant leak detected: {overlap}"
        assert conv_u2.id in u2_conv_ids
        assert conv_u2.id not in u1_conv_ids
        latency = time.time() - t0
        print(f" -> SUCCESS in {latency:.2f}s | User 1 convs: {len(u1_conv_ids)}, User 2 convs: {len(u2_conv_ids)} (Zero overlap)")
        results["Test F"] = f"PASS (Strict isolation verified, {latency:.2f}s)"
    except Exception as e:
        print(f" -> FAILED: {type(e).__name__}: {e}")
        results["Test F"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # Test G: Test a longer question (800+ chars)
    # --------------------------------------------------------------------------
    print("\n[TEST G] Testing long comprehensive inquiry...")
    long_prompt = (
        "I am a third-year Computer Science student at a public university in Dhaka. "
        "Over the past 6 months, I built an e-commerce platform using Django 5, PostgreSQL, and Bootstrap 5. "
        "It features custom user authentication with JWT, role-based access control, a product catalog with full-text search, "
        "an asynchronous shopping cart with Redis caching, and an integration with SSLCommerz payment gateway. "
        "I deployed it on Render with WhiteNoise static asset compression. "
        "However, when I apply for junior software engineer roles, recruiters ask whether I know microservices, Docker, Kubernetes, "
        "and Golang. Should I rewrite my monolith into microservices, or should I focus on deepening my PostgreSQL indexing, query optimization, "
        "and automated CI/CD pipeline skills? What is the most practical strategy for landing my first software engineer job in Bangladesh?"
    )
    t0 = time.time()
    try:
        u_g, a_g = ChatService.send_user_message(conv1, long_prompt, ai_service=service)
        latency = time.time() - t0
        print(f" -> SUCCESS in {latency:.2f}s | Prompt length: {len(long_prompt)} chars | Reply length: {len(a_g.message_text)} chars")
        print(f" -> Reply: {a_g.message_text[:90]}...")
        results["Test G"] = f"PASS ({latency:.2f}s)"
    except Exception as e:
        print(f" -> FAILED: {type(e).__name__}: {e}")
        results["Test G"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # Test H: Simulate timeout and verify recovery
    # --------------------------------------------------------------------------
    print("\n[TEST H] Simulating 504 Deadline Exceeded and verifying retry/recovery...")
    t0 = time.time()
    try:
        # Mocking generate_content to simulate 1 transient 504 deadline error, then success
        call_count = 0
        original_gen = service._get_client().models.generate_content

        def mock_generate(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                from google.genai.errors import ServerError
                print(" -> [Simulated Mock] Injecting 504 DEADLINE_EXCEEDED on Attempt 1...")
                raise ServerError(504, {'error': {'code': 504, 'message': 'Deadline expired before operation could complete.', 'status': 'DEADLINE_EXCEEDED'}}, None)
            return original_gen(*args, **kwargs)

        with patch.object(service._get_client().models, 'generate_content', side_effect=mock_generate):
            u_h, a_h = ChatService.send_user_message(conv1, "How does CareerMate handle network blips gracefully?", ai_service=service)

        latency = time.time() - t0
        assert call_count == 2, f"Expected 2 attempts (1 failure + 1 retry), got {call_count}"
        print(f" -> SUCCESS in {latency:.2f}s | Recovered seamlessly on Attempt 2 after mock 504!")
        print(f" -> Reply: {a_h.message_text[:80]}...")
        results["Test H"] = f"PASS (Recovered from 504 on retry, {latency:.2f}s)"
    except Exception as e:
        print(f" -> FAILED: {type(e).__name__}: {e}")
        results["Test H"] = f"FAIL ({e})"

    # --------------------------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("VERIFICATION TEST SUMMARY")
    print("=" * 70)
    all_passed = True
    for test_name, status in results.items():
        print(f" {test_name:<10}: {status}")
        if not status.startswith("PASS"):
            all_passed = False

    print("=" * 70)
    if all_passed:
        print("ALL 8 TESTS (A-H) PASSED WITH 100% SUCCESS RATE!")
    else:
        print("SOME TESTS FAILED! INSPECT LOGS ABOVE.")
    print("=" * 70)
    return all_passed


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
