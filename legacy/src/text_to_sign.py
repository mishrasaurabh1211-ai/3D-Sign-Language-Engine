import spacy

# Load the English NLP model we downloaded earlier
print("Loading NLP Brain...")
nlp = spacy.load("en_core_web_sm")

def text_to_gloss(sentence):
    """
    Translates an English sentence into Sign Language 'Gloss'.
    Removes stop words, punctuation, and converts words to their root forms.
    """
    doc = nlp(sentence)
    gloss_sequence = []

    # Words to completely ignore (articles, "to be" verbs, etc.)
    stop_words = {"a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being"}

    for token in doc:
        # Skip punctuation and stop words
        if token.is_punct or token.text.lower() in stop_words:
            continue
        
        # Convert word to its root form (e.g., "listening" -> "listen", "mice" -> "mouse")
        root_word = token.lemma_.lower()
        gloss_sequence.append(root_word)

    return gloss_sequence

# Test the NLP pipeline
print("\n--- NLP TRANSLATOR TEST ---")
test_sentences = [
    "I am listening to you.",
    "Look at the donkey!",
    "The mice are running away.",
    "Please be quiet and shhh."
]

for sentence in test_sentences:
    gloss = text_to_gloss(sentence)
    print(f"\nEnglish: '{sentence}'")
    print(f"Sign Gloss: {gloss}")