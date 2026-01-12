import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')

faqs = {
    "What is the admission process?": 
    "The admission process includes filling the application form, document verification, and fee payment.",

    "What courses are offered?": 
    "We offer courses in Arts, Commerce & Management, and Science.",

    "What subjects are available in Arts?":
    "Arts subjects include English, Urdu, History, Sociology, Psychology, Philosophy, and Islamic Studies.",

    "What subjects are available in Commerce?":
    "Commerce and Management subjects include Commerce, Accountancy, and Management Studies.",

    "What subjects are available in Science?":
    "Science subjects include Physics, Chemistry, Mathematics, Botany, Zoology, Biotechnology, Information Technology, and Interdisciplinary Science.",

    "What is the eligibility criteria?": 
    "Students must have completed 12th grade with Mathematics.",

    "What is the fee structure?": 
    "The fee structure varies by course. Please contact the college office for details.",

    "Is hostel facility available?": 
    "Yes, hostel facilities are available for outstation students.",

    "What is the college timing?": 
    "College timing is from 9:00 AM to 4:00 PM.",

    "Is there any entrance exam?": 
    "No entrance exam is required for admission.",

    "How can I contact the college?": 
    "You can contact the college via email or phone available on the official website."
}

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

questions = list(faqs.keys())
processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_questions)

print("Chatbot is ready! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == 'exit':
        print("Chatbot: Thank you! Goodbye.")
        break

    user_input_processed = preprocess(user_input)
    user_vector = vectorizer.transform([user_input_processed])

    similarity = cosine_similarity(user_vector, tfidf_matrix)
    index = similarity.argmax()

    print("Chatbot:", faqs[questions[index]])
