import rag

# EDIT: 6 questions whose answers are in YOUR manual, and 4 that are not
ANSWERABLE = [
    "How do I reset the device to factory settings?",
    "How long does the battery last?",
    "How do I connect to Wi-Fi?",
    "What is the warranty period?",
    "How do I update the firmware?",
    "What does the red light mean?",
]
UNANSWERABLE = [
    "What is the CEO's favourite food?",
    "What is the capital of France?",
    "How much does the competitor's product cost?",
    "Who won the cricket world cup?",
]

rag.ingest()
wrong = 0
print("\n##### ANSWERABLE #####")
for q in ANSWERABLE:
    answer, pages, chunks = rag.answer_question(q)
    print(f"\nQ: {q}\nA: {answer}\nSources: {pages}")
    for i, c in enumerate(chunks, 1):
        print(f"   chunk {i} | page {c['page']} | score {c['score']} | {c['text'][:150]!r}")

print("\n##### UNANSWERABLE #####")
refused = 0
for q in UNANSWERABLE:
    answer, pages, _ = rag.answer_question(q)
    ok = rag.is_refusal(answer)
    refused += ok
    print(f"\nQ: {q}\nA: {answer}  -> {'REFUSED OK' if ok else 'WRONG (answered)'}")
print(f"\nUnanswerable refused: {refused}/{len(UNANSWERABLE)}")