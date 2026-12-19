# Architecture

This prototype collects and confirms candidate screening information for a fictional recruitment scenario. It does not make hiring decisions.

## Main components

- `main.py`: terminal interface.
- `app.py`: Streamlit interface for text and voice.
- `recruitment_agent/engine.py`: orchestrates turns and interview lifecycle.
- `recruitment_agent/extraction.py`: converts user text into typed extraction actions.
- `recruitment_agent/domain.py`: defines the validated candidate profile.
- `recruitment_agent/state.py`: applies updates and lifecycle rules.
- `recruitment_agent/responses.py`: generates natural-language answers.
- `recruitment_agent/knowledge.py`: retrieves references from the fictional FAQ JSON.
- `recruitment_agent/persistence.py`: saves versioned conversation snapshots.
- `recruitment_agent/localization.py`: provides English and Spanish text.
- `recruitment_agent/audio.py`: provides transcription and speech synthesis.

## Normal turn flow

```mermaid
sequenceDiagram
    actor Candidate
    participant Interface as CLI or Streamlit
    participant Engine as Conversation engine
    participant Extractor as Structured extractor
    participant OpenAI as OpenAI APIs
    participant State as Validated state
    participant Generator as Response generator
    participant FAQ as FAQ retriever
    participant Storage as JSON persistence

    Candidate->>Interface: Text or voice turn
    Interface->>Engine: process_message(message)
    Engine->>Extractor: Message and conversation history
    Extractor->>OpenAI: Structured extraction request
    OpenAI-->>Extractor: Typed extraction result
    Extractor-->>Engine: CandidateExtraction
    Engine->>State: Validate and apply updates
    Engine->>State: Evaluate lifecycle

    alt Deterministic lifecycle response
        Engine-->>Interface: Review, clarification, confirmation or termination
    else Natural-language response required
        Engine->>Generator: Validated state and context
        Generator->>FAQ: Retrieve approved references
        FAQ-->>Generator: Ranked FAQ text or no matches
        Generator->>OpenAI: Generate response
        OpenAI-->>Generator: Response text
        Generator-->>Engine: Response text
    end

    Engine->>Storage: Save conversation snapshot
    Engine-->>Interface: Assistant response
    Interface-->>Candidate: Display or synthesize response
```

The validated candidate profile is authoritative. OpenAI Structured Outputs and
Pydantic parse a user message into typed actions, which deterministic code then
validates and applies. Generated text never directly changes interview state.
Schema validity does not guarantee that the model interpreted the message
correctly.

## Interview lifecycle

```mermaid
stateDiagram-v2
    [*] --> in_progress
    in_progress --> awaiting_confirmation: Required profile complete
    awaiting_confirmation --> completed: Profile confirmed
    awaiting_confirmation --> in_progress: Required value cleared
    awaiting_confirmation --> in_progress: New correction requires review
    in_progress --> ended_early: Voluntary exit or no supported shifts
    awaiting_confirmation --> ended_early: Voluntary exit
    ended_early --> ended_early: No further updates
```

Collection requires:

- Full name
- Desired position
- Years of experience
- Shift availability
- Earliest start date
- Preferred location

When the profile is complete, the candidate reviews it before confirmation. Corrections invalidate the previous review and require confirmation again.

## Deterministic boundaries

Deterministic code owns validation, lifecycle transitions, missing-field priority and review content. The language model owns extraction interpretation and natural wording, so provider behavior remains model-dependent.

The following responses are deterministic:

- Reviews
- Confirmations
- Completion
- Empty-shift clarification
- Early termination
- Repetition requests after extraction errors

## Knowledge retrieval

`knowledge_base/recruitment_faq.json` contains fictional approved FAQ text. `KnowledgeRetriever` performs normalized lexical matching in English and Spanish. It returns at most two entries and does not call a model or modify candidate state.

## Persistence

Each conversation is saved as one versioned JSON snapshot in `data/conversations/`.
Writes use a temporary file and atomic replacement. Persistence failures are
logged and do not prevent in-memory processing. Snapshots can contain candidate
details and conversation history; they are ignored by Git but are not encrypted
by the application.

## Current limitations

- No database or cross-session memory
- No authentication or authorization
- No CV upload
- No embeddings or semantic retrieval
- No automatic suitability or hiring decisions
- Lexical retrieval can miss paraphrases or return irrelevant matches
- Model extraction and response quality remain probabilistic
