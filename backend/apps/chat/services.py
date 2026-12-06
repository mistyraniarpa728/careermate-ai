"""
Service layer managing chatbot conversations, context injection, and AI communication.
"""

from datetime import timedelta
from django.utils import timezone
from apps.accounts.models import UserProfile
from apps.ai_services.client import GeminiService
from apps.ai_services.exceptions import AIServiceError
from .models import ChatConversation, ChatMessage


class ChatService:
    """Orchestrates persistent career chat sessions with context injection."""

    MAX_MESSAGE_LENGTH = 2000
    RATE_LIMIT_WINDOW_SECONDS = 60
    MAX_MESSAGES_PER_WINDOW = 15

    @staticmethod
    def serialize_profile_context(profile: UserProfile) -> dict:
        """Serializes user background to anchor the AI's advice."""
        return {
            'full_name': profile.user.full_name,
            'role': profile.user.get_role_display(),
            'headline': profile.headline,
            'target_career': profile.target_career,
            'city': profile.city,
            'country': profile.country,
            'skills': [{'skill_name': s.skill_name} for s in profile.skills.all()],
            'educations': [
                {
                    'institution': e.institution,
                    'degree': e.degree,
                    'field_of_study': e.field_of_study,
                }
                for e in profile.educations.all()
            ],
        }

    @classmethod
    def create_new_conversation(cls, profile: UserProfile, title: str = "New Career Consultation") -> ChatConversation:
        """Initializes a new conversation and seeds it with an introductory message."""
        conversation = ChatConversation.objects.create(
            profile=profile,
            title=title
        )

        greeting = (
            f"Hello {profile.user.first_name or 'there'}! I am CareerMate AI, your dedicated career strategist "
            f"and technical mentor. Whether you want to explore career tracks, review your CV bullet points, "
            f"simulate technical interview questions, or understand salary trends in Bangladesh, I'm here to help. "
            f"What would you like to focus on today?"
        )

        ChatMessage.objects.create(
            conversation=conversation,
            sender='assistant',
            message_text=greeting
        )

        return conversation

    @classmethod
    def get_or_create_active_conversation(cls, profile: UserProfile, conversation_id: int = None) -> ChatConversation:
        """Fetches specified conversation or latest active conversation, creating one if none exist."""
        if conversation_id:
            return profile.chat_conversations.get(pk=conversation_id)

        latest = profile.chat_conversations.first()
        if latest:
            return latest

        return cls.create_new_conversation(profile)

    @classmethod
    def build_sanitized_history(
        cls,
        conversation: ChatConversation,
        current_user_text: str,
        max_turns: int = 10
    ) -> list[dict]:
        """
        Builds a strictly validated, alternating multi-turn conversation history for Gemini.

        Guarantees:
        1. Alternating turns: user -> model -> user -> model -> ... -> user.
        2. Merges consecutive messages of the same role (e.g. from failed retries).
        3. Ensures the sequence starts with 'user' (prepends user intro if seeded with assistant greeting).
        4. Guarantees the sequence ends with the current user prompt.
        5. Caps history length to prevent token explosion and latency spikes.
        """
        # Fetch the last 15 messages in chronological order
        raw_records = list(conversation.messages.exclude(message_text="").order_by('created_at'))
        
        turns: list[dict] = []

        for msg in raw_records:
            role = 'user' if msg.sender == 'user' else 'model'
            text = msg.message_text.strip()
            if not text:
                continue

            if not turns:
                if role == 'model':
                    # If dialogue begins with model greeting, prepend initial user greeting to maintain alternating protocol
                    turns.append({'role': 'user', 'text': 'Hello CareerMate AI'})
                turns.append({'role': role, 'text': text})
            else:
                last_turn = turns[-1]
                if last_turn['role'] == role:
                    # Merge consecutive messages of same role to preserve context without violating alternation
                    last_turn['text'] = f"{last_turn['text']}\n\n{text}"
                else:
                    turns.append({'role': role, 'text': text})

        # Ensure the final turn is role 'user' with the current prompt
        if not turns:
            turns.append({'role': 'user', 'text': current_user_text})
        else:
            if turns[-1]['role'] == 'user':
                # The latest user message in DB might already be current_user_text
                if turns[-1]['text'] != current_user_text:
                    turns[-1]['text'] = current_user_text
            else:
                turns.append({'role': 'user', 'text': current_user_text})

        # Trim to max_turns while ensuring history begins with 'user'
        if len(turns) > max_turns:
            turns = turns[-max_turns:]
            if turns[0]['role'] != 'user':
                turns = turns[1:]

        # Cap individual turn lengths to prevent giant payloads
        for turn in turns:
            if len(turn['text']) > 2500:
                turn['text'] = turn['text'][:2500] + " ...[truncated]"

        return turns

    @classmethod
    def send_user_message(
        cls,
        conversation: ChatConversation,
        text: str,
        ai_service: GeminiService = None
    ) -> tuple[ChatMessage, ChatMessage]:
        """
        Validates message input, saves user message, calls Gemini with conversational context,
        and records the assistant reply.
        """
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Message cannot be empty.")

        if len(clean_text) > cls.MAX_MESSAGE_LENGTH:
            raise ValueError(f"Message exceeds maximum allowed length of {cls.MAX_MESSAGE_LENGTH} characters.")

        # Rate limiting: check recent messages in time window
        recent_threshold = timezone.now() - timedelta(seconds=cls.RATE_LIMIT_WINDOW_SECONDS)
        recent_count = ChatMessage.objects.filter(
            conversation__profile=conversation.profile,
            sender='user',
            created_at__gte=recent_threshold
        ).count()

        if recent_count >= cls.MAX_MESSAGES_PER_WINDOW:
            raise AIServiceError(
                f"You have sent too many messages recently. Please pause for a moment before sending another."
            )

        # Auto-update generic title on first user turn
        if conversation.title in ("New Career Consultation", "New Career Chat", "New Career Conversation"):
            snippet = " ".join(clean_text.split()[:5])
            if snippet:
                conversation.title = snippet.capitalize()[:60]
                conversation.save(update_fields=['title'])

        # 1. Record User Message in database (preserved even if AI call fails)
        user_message = ChatMessage.objects.create(
            conversation=conversation,
            sender='user',
            message_text=clean_text
        )

        # 2. Build Multi-turn History with alternating turn validation
        history = cls.build_sanitized_history(conversation, clean_text)

        # 3. Call AI Service with resilient client
        service = ai_service or GeminiService()
        profile_context = cls.serialize_profile_context(conversation.profile)
        assistant_reply_text = service.send_chat_message(history, user_profile_data=profile_context)

        # 4. Record Assistant Message in database
        assistant_message = ChatMessage.objects.create(
            conversation=conversation,
            sender='assistant',
            message_text=assistant_reply_text
        )

        conversation.updated_at = timezone.now()
        conversation.save(update_fields=['updated_at'])

        return user_message, assistant_message
